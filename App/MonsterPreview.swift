import Metal
import SceneKit
import SwiftUI
import simd

struct PreviewOptions: Equatable {
    var wireframe = false
    var bones = false
    var cel = true
    var lightAngle: Float = 30
    var view = 0  // 0 free, 1 front, 2 side, 3 back
    var viewToken = 0
    var playing = true
    var unlit = false
}

/// SceneKit preview with CPU skinning (identical math to the exported GLB).
struct MonsterPreview: UIViewRepresentable {
    @ObservedObject var studio: Studio
    var options: PreviewOptions

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> SCNView {
        let v = SCNView()
        v.scene = context.coordinator.scene
        v.allowsCameraControl = true
        v.backgroundColor = UIColor(red: 0.86, green: 0.9, blue: 0.94, alpha: 1)
        v.antialiasingMode = .multisampling4X
        v.delegate = context.coordinator
        v.isPlaying = true
        v.rendersContinuously = true
        v.pointOfView = context.coordinator.cameraNode
        context.coordinator.view = v
        let c = context.coordinator
        studio.thumbnailer = { [weak c] in c?.thumbnail() }
        return v
    }

    func updateUIView(_ v: SCNView, context: Context) {
        let c = context.coordinator
        c.lock.lock()
        if c.generation != studio.generation, let m = studio.monster, let rig = studio.rig {
            c.generation = studio.generation
            c.setMonster(m, rig: rig, baked: studio.baked)
        }
        if c.clipName != studio.clip {
            c.clipName = studio.clip
            c.clipStart = CACurrentMediaTime()
        }
        c.showBones = options.bones
        c.cel = options.cel
        c.playing = options.playing
        c.unlit = options.unlit
        c.lock.unlock()
        v.debugOptions = options.wireframe ? [.renderAsWireframe] : []
        c.keyLight.eulerAngles = SCNVector3(-0.9, options.lightAngle * .pi / 180, 0)
        if c.viewToken != options.viewToken {
            c.viewToken = options.viewToken
            c.snapCamera(options.view, in: v)
        }
    }

    final class Coordinator: NSObject, SCNSceneRendererDelegate {
        let scene = SCNScene()
        let cameraNode = SCNNode()
        let keyLight = SCNNode()
        let modelNode = SCNNode()
        let boneNode = SCNNode()
        weak var view: SCNView?
        let lock = NSLock()
        var generation = -1
        var clipName = ""
        var clipStart = CACurrentMediaTime()
        var showBones = false
        var cel = true
        var playing = true
        var unlit = false
        var viewToken = 0
        var mesh: RenderMesh?
        var rig: Rig?
        var baked: [String: BakedClip] = [:]
        var fps: Float = 24
        var center = SCNVector3(0, 0.4, 0)
        var radius: Float = 1
        var lastCel: Bool?
        var lastFrameKey = ""
        var texImage: CGImage?

        override init() {
            super.init()
            let cam = SCNCamera()
            cam.zNear = 0.01
            cam.zFar = 100
            cam.fieldOfView = 35
            cameraNode.camera = cam
            scene.rootNode.addChildNode(cameraNode)
            let key = SCNLight()
            key.type = .directional
            key.intensity = 900
            keyLight.light = key
            scene.rootNode.addChildNode(keyLight)
            let amb = SCNLight()
            amb.type = .ambient
            amb.intensity = 420
            let ambNode = SCNNode()
            ambNode.light = amb
            scene.rootNode.addChildNode(ambNode)
            let ground = SCNPlane(width: 60, height: 60)
            ground.firstMaterial?.diffuse.contents = UIColor(red: 0.78, green: 0.83, blue: 0.8, alpha: 1)
            ground.firstMaterial?.lightingModel = .lambert
            let groundNode = SCNNode(geometry: ground)
            groundNode.eulerAngles.x = -.pi / 2
            scene.rootNode.addChildNode(groundNode)
            scene.rootNode.addChildNode(modelNode)
            scene.rootNode.addChildNode(boneNode)
            snapCamera(0, in: nil)
        }

        func setMonster(_ m: Monster, rig: Rig, baked: [BakedClip]) {
            mesh = splitByFaceSlot(m)
            texImage = m.texture.flatMap { t -> CGImage? in
                let data = Data(t.rgba) as CFData
                guard let prov = CGDataProvider(data: data) else { return nil }
                return CGImage(width: t.w, height: t.h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: t.w * 4,
                               space: CGColorSpaceCreateDeviceRGB(),
                               bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                               provider: prov, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
            }
            self.rig = rig
            self.baked = Dictionary(uniqueKeysWithValues: baked.map { ($0.name, $0) })
            fps = Float(m.quality.fps)
            var lo = V3(repeating: 1e9), hi = V3(repeating: -1e9)
            for p in m.verts { lo = simd_min(lo, p); hi = simd_max(hi, p) }
            let c = (lo + hi) / 2
            center = SCNVector3(c.x, c.y, c.z)
            radius = max(simd_length(hi - lo) / 2, 0.2)
            clipStart = CACurrentMediaTime()
            lastFrameKey = ""
            DispatchQueue.main.async { self.snapCamera(0, in: self.view) }
        }

        /// Fixed 3/4 view picture for the library and the export folder, independent of the user's camera.
        func thumbnail(size: CGFloat = 256) -> UIImage? {
            guard mesh != nil, let dev = MTLCreateSystemDefaultDevice() else { return nil }
            let r = SCNRenderer(device: dev, options: nil)
            r.scene = scene
            let cam = SCNNode()
            cam.camera = cameraNode.camera?.copy() as? SCNCamera
            let yaw: Float = 0.5, d = radius * 3.4
            cam.position = SCNVector3(center.x + d * sin(yaw), center.y + d * 0.25, center.z + d * cos(yaw))
            cam.look(at: center)
            scene.rootNode.addChildNode(cam)
            defer { cam.removeFromParentNode() }
            r.pointOfView = cam
            let showBones = boneNode.isHidden
            boneNode.isHidden = true
            defer { boneNode.isHidden = showBones }
            return r.snapshot(atTime: CACurrentMediaTime(), with: CGSize(width: size, height: size), antialiasingMode: .multisampling4X)
        }

        func snapCamera(_ mode: Int, in v: SCNView?) {
            let yaw: Float = [0.6, 0, .pi / 2, .pi][min(max(mode, 0), 3)]
            let d = radius * 3.9
            let lift: Float = mode == 0 ? 0.35 : 0.06  // front/side/back: nearly level, so the outline matches the drawing
            let pos = SCNVector3(center.x + d * sin(yaw), center.y + d * lift, center.z + d * cos(yaw))
            cameraNode.position = pos
            cameraNode.look(at: center)
            v?.pointOfView = cameraNode
        }

        func renderer(_ renderer: SCNSceneRenderer, updateAtTime time: TimeInterval) {
            lock.lock()
            defer { lock.unlock() }
            guard let mesh = mesh, let rig = rig, let clip = baked[clipName] ?? baked["idle"] else { return }
            let dur = clip.times.last ?? 1
            var t = Float(CACurrentMediaTime() - clipStart)
            if !playing { t = 0 }
            if clip.loop { t = t.truncatingRemainder(dividingBy: max(dur, 0.01)) } else {
                t = t.truncatingRemainder(dividingBy: dur + 0.6)  // replay one-shots with a short pause
                t = min(t, dur)
            }
            let fi = min(Int(t * fps), clip.frames.count - 1)
            let key = "\(clipName)#\(fi)#\(showBones)#\(cel)#\(unlit)"
            if key == lastFrameKey { return }
            lastFrameKey = key
            let G = clip.frames[fi].G
            modelNode.geometry = makeGeometry(mesh, G: G, rig: rig)
            boneNode.geometry = showBones ? boneGeometry(G: G, rig: rig) : nil
        }

        private func makeGeometry(_ mm: RenderMesh, G: [M4], rig: Rig) -> SCNGeometry {
            let S: [M4] = G.enumerated().map { i, M in
                var IB = matrix_identity_float4x4
                IB.columns.3 = SIMD4(-rig.head[i], 1)
                return M * IB
            }
            var pos = [SCNVector3](), nrm = [SCNVector3](), col = [SCNVector3]()
            pos.reserveCapacity(mm.verts.count)
            for i in 0..<mm.verts.count {
                let p = SIMD4(mm.verts[i], 1), n = SIMD4(mm.normals[i], 0)
                var ap = SIMD4<Float>(0, 0, 0, 0), an = SIMD4<Float>(0, 0, 0, 0)
                let j = mm.joints[i], w = mm.weights[i]
                for k in 0..<4 where w[k] > 0 {
                    let M = S[Int(j[k])]
                    ap += w[k] * (M * p)
                    an += w[k] * (M * n)
                }
                pos.append(SCNVector3(ap.x, ap.y, ap.z))
                let nn = unit(V3(an.x, an.y, an.z))
                nrm.append(SCNVector3(nn.x, nn.y, nn.z))
                let c = mm.color[i]
                col.append(SCNVector3(c.x, c.y, c.z))
            }
            let idx = mm.faces.flatMap { [UInt32($0.x), UInt32($0.y), UInt32($0.z)] }
            var sources = [SCNGeometrySource(vertices: pos), SCNGeometrySource(normals: nrm)]
            if texImage != nil {
                sources.append(SCNGeometrySource(textureCoordinates: mm.uv.map { CGPoint(x: CGFloat($0.x), y: CGFloat($0.y)) }))
            } else {
                sources.append(colorSource(col))
            }
            let g = SCNGeometry(sources: sources, elements: [SCNGeometryElement(indices: idx, primitiveType: .triangles)])
            let mat = SCNMaterial()
            mat.diffuse.contents = texImage ?? UIColor.white
            mat.lightingModel = unlit ? .constant : .lambert
            if cel && !unlit {
                mat.shaderModifiers = [.lightingModel: """
                float ndl = max(0.0, dot(_surface.normal, _light.direction));
                float band = ndl > 0.45 ? 1.0 : (ndl > 0.05 ? 0.72 : 0.5);
                _lightingContribution.diffuse += (band * _light.intensity.rgb);
                """]
            }
            g.materials = [mat]
            return g
        }

        private func colorSource(_ c: [SCNVector3]) -> SCNGeometrySource {
            var f = [Float]()
            f.reserveCapacity(c.count * 3)
            for v in c { f += [Float(v.x), Float(v.y), Float(v.z)] }
            let data = f.withUnsafeBufferPointer { Data(buffer: $0) }
            return SCNGeometrySource(data: data, semantic: .color, vectorCount: c.count, usesFloatComponents: true,
                                     componentsPerVector: 3, bytesPerComponent: 4, dataOffset: 0, dataStride: 12)
        }

        private func boneGeometry(G: [M4], rig: Rig) -> SCNGeometry {
            var pts = [SCNVector3]()
            var idx = [UInt32]()
            for i in 0..<rig.names.count where rig.parent[i] >= 0 {
                let a = G[rig.parent[i]].columns.3, b = G[i].columns.3
                idx += [UInt32(pts.count), UInt32(pts.count + 1)]
                pts += [SCNVector3(a.x, a.y, a.z), SCNVector3(b.x, b.y, b.z)]
            }
            let g = SCNGeometry(sources: [SCNGeometrySource(vertices: pts)],
                                elements: [SCNGeometryElement(indices: idx, primitiveType: .line)])
            let m = SCNMaterial()
            m.diffuse.contents = UIColor.systemPink
            m.lightingModel = .constant
            m.readsFromDepthBuffer = false
            g.materials = [m]
            return g
        }
    }
}
