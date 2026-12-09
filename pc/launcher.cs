using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

class MonsterForgeLauncher
{
    [STAThread]
    static void Main()
    {
        string d = AppDomain.CurrentDomain.BaseDirectory;
        string py = Path.Combine(d, "ComfyUI_windows_portable", "python_embeded", "pythonw.exe");
        if (!File.Exists(py))
        {
            MessageBox.Show("ComfyUI が見つかりません。先に install.bat を実行してください。", "MonsterForge PC");
            return;
        }
        var psi = new ProcessStartInfo(py, "-s \"" + Path.Combine(d, "monsterforge_pc.py") + "\" --window");
        psi.WorkingDirectory = d;
        psi.UseShellExecute = false;
        psi.CreateNoWindow = true;
        Process.Start(psi);
    }
}
