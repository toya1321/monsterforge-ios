
## face_mesh.npz
The face part of the mesh of "VRM1_Constraint_Twist_Sample.vrm" (pixiv Inc., VRM Public License 1.0, which allows modification and redistribution), cut to the face and scaled so the span from the eyes to the chin is 1. MonsterForge puts it in place of the generated face, sized to the drawing.

## head_mesh.npz
The whole head skin (face, skull, ears, neck down to the shoulders) of the same "VRM1_Constraint_Twist_Sample.vrm" (pixiv Inc., VRM Public License 1.0), in the same units as face_mesh.npz. MonsterForge replaces the generated head's skin with it; only the generated hair stays.

## heads/*.npz (sample heads to choose from)
Head skin meshes (face, skull, ears, neck) taken from these VRM models and normalised like face_mesh.npz; MonsterForge picks the one whose proportions (nose and mouth height, the face outline's shape) are closest to the drawing:
- VRM1_Constraint_Twist_Sample - pixiv Inc., VRM Public License 1.0
- AvatarSample_A, AvatarSample_B, AvatarSample_C - pixiv Inc. (VRoid Studio sample models; may be altered and redistributed under VRoid's conditions of use: https://vroid.pixiv.help/hc/en-us/articles/4402394424089)
- Darkness_Shibu, HairSample_Female, HairSample_Male, Sakurada_Fumiriya, Sendagaya_Shibu, Sendagaya_Shino, Victoria_Rubin, Vita, Vivi - VRoid Project / pixiv Inc., CC0
(source files: https://github.com/madjin/vrm-samples; the script that made them: pc/tools_head_extract.py)
