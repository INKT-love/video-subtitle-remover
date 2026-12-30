using System;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Windows.Forms;

class Launcher {
    [STAThread]
    static int Main() {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        string log = Path.Combine(root, "VSR-GPU.log");
        try {
            using (StreamWriter writer = new StreamWriter(log, true, new UTF8Encoding(false))) {
                object sync = new object();
                writer.AutoFlush = true;
                writer.WriteLine("=== " + DateTime.Now.ToString("s") + " ===");
                ProcessStartInfo info = new ProcessStartInfo(Path.Combine(root, "Python", "python.exe"));
                info.Arguments = "-u -X utf8 launch.py";
                info.WorkingDirectory = Path.Combine(root, "app");
                info.UseShellExecute = false;
                info.CreateNoWindow = true;
                info.RedirectStandardOutput = true;
                info.RedirectStandardError = true;
                info.StandardOutputEncoding = Encoding.UTF8;
                info.StandardErrorEncoding = Encoding.UTF8;
                info.EnvironmentVariables["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True";
                using (Process process = new Process()) {
                    process.StartInfo = info;
                    DataReceivedEventHandler output = delegate(object sender, DataReceivedEventArgs e) {
                        if (e.Data != null) lock (sync) writer.WriteLine(e.Data);
                    };
                    process.OutputDataReceived += output;
                    process.ErrorDataReceived += output;
                    process.Start();
                    process.BeginOutputReadLine();
                    process.BeginErrorReadLine();
                    process.WaitForExit();
                    if (process.ExitCode != 0)
                        MessageBox.Show("VSR exited with an error. See:\n" + log, "VSR GPU", MessageBoxButtons.OK, MessageBoxIcon.Error);
                    return process.ExitCode;
                }
            }
        } catch (Exception e) {
            MessageBox.Show(e.Message + "\n" + log, "VSR GPU", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
