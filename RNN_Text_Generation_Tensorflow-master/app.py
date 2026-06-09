import tkinter as tk
from tkinter import messagebox
import subprocess
import sys
import threading
import queue
import os

# 创建一个队列用于线程间通信
output_queue = queue.Queue()


class RNNTextGeneratorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("RNN文本生成")
        self.root.geometry("800x600")  # 设置窗口大小
        self.root.configure(bg="#f0f0f0")

        # 设置中文字体
        self.font_config = ("SimHei", 10)

        # 创建框架
        self.input_frame = tk.Frame(root, padx=15, pady=15, bg="#f0f0f0")
        self.input_frame.pack(fill=tk.X)

        self.output_frame = tk.Frame(root, padx=15, pady=15, bg="#f0f0f0")
        self.output_frame.pack(fill=tk.BOTH, expand=True)

        # 语言选择
        self.language_var = tk.StringVar(value="english")
        language_frame = tk.Frame(self.input_frame, bg="#f0f0f0")
        language_frame.grid(row=0, column=3, rowspan=1, padx=20)

        english_radio = tk.Radiobutton(language_frame, text="英文", variable=self.language_var, value="english",
                                       font=self.font_config, bg="#f0f0f0")
        english_radio.pack(side=tk.LEFT, padx=15)

        chinese_radio = tk.Radiobutton(language_frame, text="中文", variable=self.language_var, value="chinese",
                                       font=self.font_config, bg="#f0f0f0")
        chinese_radio.pack(side=tk.LEFT, padx=15)

        # 输入区域
        self.create_input_widgets()

        # 输出区域
        self.create_output_widgets()

        # 模型路径验证
        self.check_model_path()

    def create_input_widgets(self):
        # 输入文件路径
        tk.Label(self.input_frame, text="文本文件路径:", font=self.font_config, bg="#f0f0f0").grid(row=1, column=0,
                                                                                                   sticky=tk.W, pady=8)
        self.input_file_var = tk.StringVar(value="data/shakespeare.txt")
        input_file_entry = tk.Entry(self.input_frame, textvariable=self.input_file_var, width=60, font=self.font_config)
        input_file_entry.grid(row=1, column=1, pady=8, padx=5)
        browse_btn = tk.Button(self.input_frame, text="浏览", command=self.browse_file, font=self.font_config,
                               bg="#e0e0e0", relief=tk.RAISED, padx=8)
        browse_btn.grid(row=1, column=2, padx=5)

        # 测试前缀
        tk.Label(self.input_frame, text="测试前缀:", font=self.font_config, bg="#f0f0f0").grid(row=2, column=0,
                                                                                               sticky=tk.W, pady=8)
        self.test_prefix_var = tk.StringVar(value="The ")
        test_prefix_entry = tk.Entry(self.input_frame, textvariable=self.test_prefix_var, width=60,
                                     font=self.font_config)
        test_prefix_entry.grid(row=2, column=1, pady=8, padx=5)

        # 检查点文件路径
        tk.Label(self.input_frame, text="检查点文件路径:", font=self.font_config, bg="#f0f0f0").grid(row=3, column=0,
                                                                                                     sticky=tk.W,
                                                                                                     pady=8)
        self.ckpt_file_var = tk.StringVar(value="saved/english_model.ckpt")
        ckpt_file_entry = tk.Entry(self.input_frame, textvariable=self.ckpt_file_var, width=60, font=self.font_config)
        ckpt_file_entry.grid(row=3, column=1, pady=8, padx=5)
        browse_ckpt_btn = tk.Button(self.input_frame, text="浏览", command=self.browse_ckpt_file, font=self.font_config,
                                    bg="#e0e0e0", relief=tk.RAISED, padx=8)
        browse_ckpt_btn.grid(row=3, column=2, padx=5)

        # 模式选择
        tk.Label(self.input_frame, text="模式:", font=self.font_config, bg="#f0f0f0").grid(row=4, column=0, sticky=tk.W,
                                                                                           pady=8)
        self.mode_var = tk.StringVar(value="talk")
        mode_frame = tk.Frame(self.input_frame, bg="#f0f0f0")
        mode_frame.grid(row=4, column=1, sticky=tk.W, pady=8)

        talk_radio = tk.Radiobutton(mode_frame, text="生成文本", variable=self.mode_var, value="talk",
                                    font=self.font_config, bg="#f0f0f0")
        talk_radio.pack(side=tk.LEFT, padx=15)

        train_radio = tk.Radiobutton(mode_frame, text="训练模型", variable=self.mode_var, value="train",
                                     font=self.font_config, bg="#f0f0f0")
        train_radio.pack(side=tk.LEFT, padx=15)

        # 恢复训练选项
        self.restore_var = tk.BooleanVar(value=False)
        restore_checkbox = tk.Checkbutton(self.input_frame, text="恢复训练", variable=self.restore_var,
                                          font=self.font_config, bg="#f0f0f0")
        restore_checkbox.grid(row=4, column=1, sticky=tk.E, pady=8)

        # 运行按钮
        run_button = tk.Button(self.input_frame, text="运行", command=self.run_rnn, width=15, height=2,
                               font=self.font_config, bg="#4CAF50", fg="white", relief=tk.RAISED)
        run_button.grid(row=1, column=3, rowspan=4, padx=20)

    def create_output_widgets(self):
        # 输出结果标题
        tk.Label(self.output_frame, text="输出结果:", font=self.font_config, bg="#f0f0f0").pack(anchor=tk.W, pady=5)

        # 输出文本框
        self.output_textbox = tk.Text(self.output_frame, wrap=tk.WORD, height=20, font=self.font_config)
        self.output_textbox.pack(fill=tk.BOTH, expand=True)

        # 滚动条
        scrollbar = tk.Scrollbar(self.output_textbox, command=self.output_textbox.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.output_textbox.config(yscrollcommand=scrollbar.set)

        # 设置文本框为只读
        self.output_textbox.config(state=tk.DISABLED)

    def browse_file(self):
        from tkinter import filedialog
        filename = filedialog.askopenfilename(
            title="选择文本文件",
            filetypes=[("文本文件", "*.txt"), ("所有文件", "*.*")]
        )
        if filename:
            self.input_file_var.set(filename)

    def browse_ckpt_file(self):
        from tkinter import filedialog
        filename = filedialog.askopenfilename(
            title="选择检查点文件",
            filetypes=[("检查点文件", "*.ckpt*"), ("所有文件", "*.*")]
        )
        if filename:
            # 提取基本路径（不包含扩展名）
            base_path = os.path.splitext(filename)[0]
            self.ckpt_file_var.set(base_path)

    def check_model_path(self):
        # 检查保存模型的目录是否存在，不存在则创建
        save_dir = os.path.dirname(self.ckpt_file_var.get())
        if not os.path.exists(save_dir):
            try:
                os.makedirs(save_dir)
                self.append_output(f"创建保存目录: {save_dir}")
            except Exception as e:
                self.append_output(f"无法创建保存目录: {e}")

    def append_output(self, text):
        self.output_textbox.config(state=tk.NORMAL)
        self.output_textbox.insert(tk.END, text + "\n")
        self.output_textbox.config(state=tk.DISABLED)
        self.output_textbox.see(tk.END)  # 滚动到文本框底部

    def run_rnn(self):
        input_file = self.input_file_var.get()
        test_prefix = self.test_prefix_var.get()
        ckpt_file = self.ckpt_file_var.get()
        mode = self.mode_var.get()
        restore = self.restore_var.get()
        language = self.language_var.get()

        # 验证输入
        if not input_file.strip():
            messagebox.showerror("错误", "请输入文本文件路径")
            return

        if not os.path.exists(input_file) and mode == "train":
            messagebox.showerror("错误", f"文件不存在: {input_file}")
            return

        # 清空输出框
        self.output_textbox.config(state=tk.NORMAL)
        self.output_textbox.delete(1.0, tk.END)
        self.output_textbox.config(state=tk.DISABLED)

        # 显示运行信息
        self.append_output(f"正在{mode}模式下运行...")
        if mode == "train" and restore:
            self.append_output("将尝试恢复之前的训练...")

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

                # 如果是中文模式，添加额外的参数
                if language == "chinese":
                    if mode == "train":
                        command.extend([
                            "--batch_size=32",  # 修正：移除未识别的--test_mode参数
                            "--seq_length=50"
                        ])

                # 如果是训练模式且勾选了恢复训练
                if mode == "train" and restore:
                    command.append('--restore')

                self.append_output(f"执行命令: {' '.join(command)}")

                # 执行命令并捕获输出，明确指定utf-8编码
                process = subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    universal_newlines=True,  # 使用文本模式
                    encoding='utf-8',  # 明确指定utf-8编码
                    bufsize=1
                )

                # 处理标准输出
                for line in iter(process.stdout.readline, ''):
                    output_queue.put(line.rstrip())

                # 等待进程结束
                process.wait()

                # 获取标准错误
                stderr = process.stderr.read()
                if stderr:
                    output_queue.put(f"错误: {stderr}")

                # 在主线程中更新UI
                self.root.after(0, lambda: self.process_complete(process.returncode))

            except Exception as e:
                error_msg = f"发生意外错误: {str(e)}"
                self.root.after(0, lambda: self.append_output(error_msg))
                self.root.after(0, lambda: messagebox.showerror("错误", error_msg))

        # 启动线程
        threading.Thread(target=run_command, daemon=True).start()
        # 开始更新输出文本框
        self.update_output_textbox()

    def update_output_textbox(self):
        try:
            # 从队列中获取输出并更新文本框
            while not output_queue.empty():
                line = output_queue.get()
                self.append_output(line)
        except queue.Empty:
            pass

        # 如果进程还在运行，继续检查队列
        self.root.after(100, self.update_output_textbox)

    def process_complete(self, returncode):
        if returncode == 0:
            if self.mode_var.get() == 'talk':
                self.append_output("\n文本生成完成!")
            else:
                self.append_output("\n训练完成!")
            messagebox.showinfo("成功", "操作已成功完成")
        else:
            self.append_output(f"\n操作失败，返回代码: {returncode}")
            messagebox.showerror("错误", f"操作失败，返回代码: {returncode}")


if __name__ == "__main__":
    root = tk.Tk()
    app = RNNTextGeneratorApp(root)
    root.mainloop()