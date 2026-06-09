import tkinter as tk
from tkinter import messagebox
import subprocess
import sys
import threading


def run_rnn():
    input_file = input_file_entry.get()
    test_prefix = test_prefix_entry.get()
    ckpt_file = ckpt_file_entry.get()
    mode = mode_var.get()

    # 验证输入
    if not input_file.strip():
        messagebox.showerror("错误", "请输入文本文件路径")
        return

    # 禁用按钮防止重复点击
    run_button.config(state=tk.DISABLED)
    output_textbox.delete(1.0, tk.END)
    output_textbox.insert(tk.END, f"正在{mode}模式下运行...\n")

    # 在单独线程中运行命令，避免界面冻结
    def run_command():
        try:
            # 构建命令
            command = [
                sys.executable,  # 使用当前Python解释器
                'rnn_tf.py',
                f'--input_file={input_file}',
                f'--test_prefix={test_prefix}',
                f'--ckpt_file={ckpt_file}',
                f'--mode={mode}'
            ]

            # 执行命令并捕获输出
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True  # 等价于text=True
            )

            # 实时读取标准输出
            def read_stdout():
                for line in process.stdout:
                    root.after(0, lambda line=line: output_textbox.insert(tk.END, line))
                    root.after(0, lambda: output_textbox.see(tk.END))
                stdout, stderr = process.communicate()
                root.after(0, lambda: update_ui(process.returncode, stdout, stderr))

            # 启动读取线程
            threading.Thread(target=read_stdout, daemon=True).start()

        except Exception as e:
            root.after(0, lambda: messagebox.showerror("错误", f"发生意外错误: {str(e)}"))
        finally:
            # 重新启用按钮
            root.after(0, lambda: run_button.config(state=tk.NORMAL))

    # 启动线程
    threading.Thread(target=run_command, daemon=True).start()


def update_ui(returncode, stdout, stderr):
    if returncode == 0:
        if mode_var.get() == 'talk':
            output_textbox.insert(tk.END, stdout)
        messagebox.showinfo("成功", "操作已成功完成")
    else:
        output_textbox.insert(tk.END, f"错误: {stderr}")
        messagebox.showerror("错误", f"操作失败: {stderr}")


# 创建主窗口
root = tk.Tk()
root.title("RNN文本生成")
root.geometry("800x600")  # 设置窗口大小

# 创建框架
input_frame = tk.Frame(root, padx=10, pady=10)
input_frame.pack(fill=tk.X)

output_frame = tk.Frame(root, padx=10, pady=10)
output_frame.pack(fill=tk.BOTH, expand=True)

# 输入区域
tk.Label(input_frame, text="文本文件路径:").grid(row=0, column=0, sticky=tk.W, pady=5)
input_file_entry = tk.Entry(input_frame, width=60)
input_file_entry.insert(0, "data/shakespeare.txt")
input_file_entry.grid(row=0, column=1, pady=5)

tk.Label(input_frame, text="测试前缀:").grid(row=1, column=0, sticky=tk.W, pady=5)
test_prefix_entry = tk.Entry(input_frame, width=60)
test_prefix_entry.insert(0, "The ")
test_prefix_entry.grid(row=1, column=1, pady=5)

tk.Label(input_frame, text="检查点文件路径:").grid(row=2, column=0, sticky=tk.W, pady=5)
ckpt_file_entry = tk.Entry(input_frame, width=60)
ckpt_file_entry.insert(0, "saved/model.ckpt")
ckpt_file_entry.grid(row=2, column=1, pady=5)

tk.Label(input_frame, text="模式:").grid(row=3, column=0, sticky=tk.W, pady=5)
mode_var = tk.StringVar(value="talk")
mode_menu = tk.OptionMenu(input_frame, mode_var, "talk", "train")
mode_menu.grid(row=3, column=1, sticky=tk.W, pady=5)

# 运行按钮
run_button = tk.Button(input_frame, text="运行", command=run_rnn, width=15, height=2)
run_button.grid(row=0, column=2, rowspan=4, padx=20)

# 输出区域
tk.Label(output_frame, text="输出结果:").pack(anchor=tk.W)
output_textbox = tk.Text(output_frame, wrap=tk.WORD, height=20)
output_textbox.pack(fill=tk.BOTH, expand=True)
scrollbar = tk.Scrollbar(output_textbox, command=output_textbox.yview)
scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
output_textbox.config(yscrollcommand=scrollbar.set)

# 运行主循环
root.mainloop()