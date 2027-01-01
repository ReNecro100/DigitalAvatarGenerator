import os
from tkinter import *
from tkinter import filedialog
from tkinter.messagebox import showerror, showinfo

import requests

API_URL = "http://127.0.0.1:8000"

class DigitalAvatarGeneratorGUI(Frame):
    def __init__(self, master=None, cnf={}, **kw):
        self.root = Tk()
        self.root.title("Digital Avatar Generator")
        self.root.geometry("400x250")

        self.photo_label = Label(self.root, text="Выберите файл")
        self.photo_label.pack()

        self.photo_label_button = Button(self.root, text='Open', command=self.select_file)
        self.photo_label_button.pack()

        self.dir_label = Label(self.root, text="Выберите папку")
        self.dir_label.pack()

        self.dir_label_button = Button(self.root, text='Open', command=self.select_dir)
        self.dir_label_button.pack()

        self.text_to_tts_label = Label(self.root, text="Озвучиваемый текст")
        self.text_to_tts_label.pack()

        self.text_to_tts = Entry(self.root, width=60)
        self.text_to_tts.pack()

        self.button = Button(self.root, text='Create avatar', command=self.generate_digital_avatar)
        self.button.pack()

        self.root.mainloop()
    def select_file(self):
        filename = filedialog.askopenfilename(filetypes=[('пнгшки', '*.png *.jpg *.jpeg')])
        self.photo_label['text'] = filename
    def select_dir(self):
        dirname = filedialog.askdirectory()
        self.dir_label['text'] = dirname
    def generate_digital_avatar(self):
        if self.photo_label['text']=="Выберите файл" or self.photo_label['text']=="":
            showerror("Выберите файл", "Выберите файл")
        elif self.dir_label['text']=="Выберите папку" or self.dir_label['text']=="":
            showerror("Выберите папку", "Выберите папку")
        elif self.text_to_tts.get() == "":
            showerror("Введите послание", "Введите послание")
        else:
            with open(self.photo_label['text'], "rb") as f:
                try:
                    response = requests.post(
                        API_URL + "/create_avatar",
                        files={"photo": (os.path.basename(self.photo_label['text']), f, "image/png")},
                        data={"text": self.text_to_tts.get()},
                    )
                except Exception as e:
                    showerror("Ошибка", str(e))
            if response.status_code == 200:
                output_dir = self.dir_label['text']+"/result_avatar.mp4"
                with open(output_dir, "wb") as out:
                    out.write(response.content)
                showinfo("Успех", f"Файл сохранился в {output_dir}")
            else:
                try:
                    err_msg = response.json().get("detail", response.text)
                except ValueError:
                    err_msg = response.text
                showerror(f"Ошибка {response.status_code}", str(err_msg))

DigitalAvatarGeneratorGUI()