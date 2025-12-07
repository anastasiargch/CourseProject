import pandas as pd
import tkinter as tk
from tkinter import Tk, Label, Entry, Button, filedialog, messagebox

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import numpy as np
from numpy.linalg import norm
import matplotlib.pyplot as plt

data = pd.DataFrame()
synthetic_data = pd.DataFrame()

BG_MAIN = "#f7f7ff"
BTN_BG = "#ffffff"


def center_window(win, w, h):
    win.update_idletasks()
    sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
    x = (sw - w) // 2
    y = (sh - h) // 2
    win.geometry(f"{w}x{h}+{x}+{y}")


class MainApp:
    """Главное окно приложения"""

    def __init__(self):
        self.window = Tk()
        self.window.title("GAN Recommender – главная")
        self.window.resizable(False, False)
        self.window.configure(bg=BG_MAIN)

        center_window(self.window, 680, 300)
        self.build_ui()
        self.window.mainloop()

    def build_ui(self):
        Label(
            self.window,
            text="1. Загрузите исходный датасет в формате Excel\n",
            font=("Times New Roman", 13),
            bg=BG_MAIN
        ).place(x=40, y=25)

        Button(
            self.window,
            text="Выбрать файл",
            font=("Times New Roman", 12),
            width=20,
            bg=BTN_BG,
            command=self.load_dataset
        ).place(x=240, y=60)

        Button(
            self.window,
            text="Просмотреть датасет",
            font=("Times New Roman", 12),
            width=22,
            bg=BTN_BG,
            command=self.view_dataset
        ).place(x=230, y=110)

        Label(
            self.window,
            text="2. Обучите GAN и сгенерируйте синтетические данные.",
            font=("Times New Roman", 13),
            bg=BG_MAIN
        ).place(x=40, y=160)

        Label(
            self.window,
            text="3. Постройте рекомендации (можно с учётом синтетики).",
            font=("Times New Roman", 13),
            bg=BG_MAIN
        ).place(x=40, y=195)

        Button(
            self.window,
            text="Перейти к GAN",
            font=("Times New Roman", 12),
            width=20,
            bg=BTN_BG,
            command=self.open_gan
        ).place(x=130, y=240)

        Button(
            self.window,
            text="Перейти к рекомендациям",
            font=("Times New Roman", 12),
            width=24,
            bg=BTN_BG,
            command=self.open_recommendations
        ).place(x=350, y=240)

    def load_dataset(self):
        """Загрузка Excel и сброс синтетики"""
        global data, synthetic_data

        filepath = filedialog.askopenfilename(
            title="Выберите Excel-файл",
            filetypes=(("Excel files", "*.xlsx;*.xls"),)
        )
        if not filepath:
            return

        try:
            data = pd.read_excel(filepath)
            synthetic_data = pd.DataFrame()
        except Exception as e:
            messagebox.showerror("Ошибка чтения", f"Не удалось прочитать файл:\n{e}")
            return

        messagebox.showinfo(
            "Успех",
            f"Датасет загружен.\nСтрок: {data.shape[0]}  |  Столбцов: {data.shape[1]}"
        )

    def view_dataset(self):
        global data
        if data.empty:
            messagebox.showerror("Ошибка", "Сначала загрузите датасет.")
            return
        DataViewWindow(data)

    def open_gan(self):
        global data
        if data.empty:
            messagebox.showerror("Ошибка", "Сначала загрузите датасет.")
            return
        GANSubsystem(self.window)

    def open_recommendations(self):
        global data
        if data.empty:
            messagebox.showerror("Ошибка", "Сначала загрузите датасет.")
            return
        RecommendationSubsystem(self.window)


class DataViewWindow:
    """Окно просмотра датасета"""

    def __init__(self, df: pd.DataFrame):
        self.df = df

        self.window = tk.Toplevel()
        self.window.title("Просмотр датасета")
        self.window.configure(bg=BG_MAIN)

        center_window(self.window, 900, 600)
        self.window.grab_set()

        Label(
            self.window,
            text=f"Датасет: {df.shape[0]} строк × {df.shape[1]} столбцов",
            font=("Times New Roman", 16, "bold"),
            bg=BG_MAIN
        ).pack(pady=10)

        Label(
            self.window,
            text="Столбцы: " + ", ".join(df.columns),
            font=("Consolas", 11),
            bg=BG_MAIN,
            wraplength=880,
            justify="left"
        ).pack()

        container = tk.Frame(self.window)
        container.pack(expand=True, fill="both")

        canvas = tk.Canvas(container, bg="white")
        scroll_y = tk.Scrollbar(container, orient="vertical", command=canvas.yview)
        scroll_x = tk.Scrollbar(container, orient="horizontal", command=canvas.xview)

        canvas.configure(yscrollcommand=scroll_y.set, xscrollcommand=scroll_x.set)
        scroll_y.pack(side="right", fill="y")
        scroll_x.pack(side="bottom", fill="x")
        canvas.pack(side="left", expand=True, fill="both")

        self.table_frame = tk.Frame(canvas)
        canvas.create_window((0, 0), window=self.table_frame, anchor="nw")

        self.draw_table(self.table_frame)
        self.table_frame.update_idletasks()
        canvas.config(scrollregion=canvas.bbox("all"))
        self.table_frame.bind(
            "<Configure>",
            lambda e: canvas.config(scrollregion=canvas.bbox("all"))
        )

    def draw_table(self, parent):
        df = self.df
        for j, col in enumerate(df.columns):
            tk.Label(
                parent,
                text=col,
                bg="#d9d9d9",
                font=("Consolas", 12, "bold"),
                relief="solid",
                padx=4,
                pady=2
            ).grid(row=0, column=j, sticky="nsew")

        for i in range(len(df)):
            for j, col in enumerate(df.columns):
                tk.Label(
                    parent,
                    text=str(df.iloc[i, j]),
                    font=("Consolas", 11),
                    relief="solid",
                    padx=4,
                    pady=2
                ).grid(row=i + 1, column=j, sticky="nsew")


# ======== GAN MODELS =========
class Generator(nn.Module):
    def __init__(self, z_dim, x_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, x_dim)
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self, x_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(x_dim, 64), nn.LeakyReLU(0.2),
            nn.Linear(64, 64), nn.LeakyReLU(0.2),
            nn.Linear(64, 1), nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


class GANSubsystem:
    """Окно GAN: генерация синтетических рейтингов"""

    def __init__(self, parent):
        global data

        self.parent = parent
        self.df = data.copy()

        if "rating" not in self.df.columns:
            messagebox.showerror(
                "Ошибка",
                "Для работы GAN требуется столбец 'rating' в датасете."
            )
            return

        self.window = tk.Toplevel(self.parent)
        self.window.title("GAN – генерация синтетических рейтингов")
        self.window.configure(bg=BG_MAIN)
        self.window.resizable(False, False)
        center_window(self.window, 630, 420)
        self.window.grab_set()

        self.z_dim = 16
        self.fixed_epochs = 300
        self.fixed_batch_size = 64

        self.generator = None
        self.discriminator = None
        self.mean = None
        self.std = None

        self.build_ui()

    def build_ui(self):
        Label(
            self.window,
            text="GAN для синтетических рейтингов",
            font=("Times New Roman", 18, "bold"),
            bg=BG_MAIN
        ).grid(row=0, column=0, columnspan=2, pady=15)



        Label(
            self.window,
            text="Количество синтетических оценок:",
            font=("Times New Roman", 12),
            bg=BG_MAIN
        ).grid(row=1, column=1, sticky="w")

        self.entry_n = Entry(self.window, width=10)
        self.entry_n.insert(0, "500")
        self.entry_n.grid(row=2, column=1, sticky="w", padx=5)

        btn_frame = tk.Frame(self.window, bg=BG_MAIN)
        btn_frame.grid(row=6, column=0, columnspan=2, pady=25)

        Button(
            btn_frame,
            text="Обучить GAN",
            bg=BTN_BG,
            font=("Times New Roman", 12),
            width=18,
            command=self.train_gan
        ).grid(row=0, column=0, padx=10)

        Button(
            btn_frame,
            text="Сгенерировать",
            bg=BTN_BG,
            font=("Times New Roman", 12),
            width=18,
            command=self.generate
        ).grid(row=0, column=1, padx=10)

        Button(
            btn_frame,
            text="Показать синтетику",
            bg=BTN_BG,
            font=("Times New Roman", 12),
            width=18,
            command=self.show_synthetic
        ).grid(row=0, column=2, padx=10)

        self.status = Label(
            self.window,
            text="Статус: ожидание",
            fg="blue",
            bg=BG_MAIN,
            font=("Times New Roman", 11)
        )
        self.status.grid(row=7, column=0, columnspan=2, pady=10)

    def train_gan(self):
        epochs = self.fixed_epochs
        batch_size = self.fixed_batch_size

        df = self.df[["rating"]].astype("float32").dropna()
        if df.empty:
            messagebox.showerror("Ошибка", "Нет данных рейтингов для обучения GAN.")
            return

        x = torch.tensor(df.values, dtype=torch.float32)
        self.mean = x.mean(0, keepdim=True)
        self.std = x.std(0, keepdim=True)
        self.std[self.std == 0] = 1
        x = (x - self.mean) / self.std

        loader = DataLoader(TensorDataset(x), batch_size=batch_size, shuffle=True)

        x_dim, z_dim = x.shape[1], self.z_dim
        self.generator = Generator(z_dim, x_dim)
        self.discriminator = Discriminator(x_dim)

        opt_g = torch.optim.Adam(self.generator.parameters(), lr=0.001)
        opt_d = torch.optim.Adam(self.discriminator.parameters(), lr=0.001)
        loss_fn = nn.BCELoss()

        for _ in range(epochs):
            for (real_batch,) in loader:
                bs = real_batch.size(0)

                opt_d.zero_grad()
                real_label = torch.ones(bs, 1)
                fake_label = torch.zeros(bs, 1)

                pred_real = self.discriminator(real_batch)
                loss_real = loss_fn(pred_real, real_label)

                z = torch.randn(bs, z_dim)
                fake = self.generator(z)
                pred_fake = self.discriminator(fake.detach())
                loss_fake = loss_fn(pred_fake, fake_label)

                (loss_real + loss_fake).backward()
                opt_d.step()

                opt_g.zero_grad()
                z = torch.randn(bs, z_dim)
                fake = self.generator(z)
                pred = self.discriminator(fake)
                loss_g = loss_fn(pred, real_label)
                loss_g.backward()
                opt_g.step()

        self.status.config(text="Статус: GAN обучен!", fg="green")
        messagebox.showinfo("Готово", "Обучение GAN завершено.")

    def generate(self):
        """Генерация (user_id, item_id, rating) без перезаписи реальных пар"""
        global synthetic_data, data

        if self.generator is None or self.mean is None or self.std is None:
            messagebox.showerror("Ошибка", "Сначала обучите GAN.")
            return

        if not {"user_id", "item_id", "rating"}.issubset(data.columns):
            messagebox.showerror(
                "Ошибка",
                "Для генерации синтетики нужны столбцы: user_id, item_id, rating."
            )
            return

        try:
            n = int(self.entry_n.get())
        except:
            messagebox.showerror("Ошибка", "Некорректное число объектов.")
            return

        if n <= 0:
            messagebox.showerror("Ошибка", "Количество объектов должно быть положительным.")
            return

        users = data["user_id"].unique()
        items = data["item_id"].unique()
        if len(users) == 0 or len(items) == 0:
            messagebox.showerror("Ошибка", "Недостаточно пользователей или объектов.")
            return

        with torch.no_grad():
            z = torch.randn(n, self.z_dim)
            fake = self.generator(z)
            fake = fake * self.std + self.mean
            fake_np = np.clip(fake.numpy().reshape(-1), 1.0, 5.0)

        rows, used_pairs = [], set()
        attempts, max_attempts = 0, n * 20

        while len(rows) < n and attempts < max_attempts:
            u = np.random.choice(users)
            it = np.random.choice(items)
            attempts += 1

            if ((data["user_id"] == u) & (data["item_id"] == it)).any():
                continue

            key = (u, it)
            if key in used_pairs:
                continue

            rows.append([u, it, float(fake_np[len(rows)])])
            used_pairs.add(key)

        if not rows:
            messagebox.showerror("Ошибка", "Не удалось сгенерировать новые пары user-item.")
            return

        synthetic_data = pd.DataFrame(rows, columns=["user_id", "item_id", "rating"])
        synthetic_data["user_id"] = synthetic_data["user_id"].astype(data["user_id"].dtype)
        synthetic_data["item_id"] = synthetic_data["item_id"].astype(data["item_id"].dtype)
        synthetic_data["rating"] = synthetic_data["rating"].astype(float)

        messagebox.showinfo(
            "Готово",
            f"Сгенерировано {len(synthetic_data)} синтетических оценок."
        )
        self.status.config(
            text=f"Статус: синтетика создана ({len(synthetic_data)} строк)",
            fg="green"
        )

    def show_synthetic(self):
        global synthetic_data
        if synthetic_data.empty:
            messagebox.showerror("Ошибка", "Синтетические данные ещё не созданы.")
            return
        DataViewWindow(synthetic_data)


class RecommendationSubsystem:
    """User-based рекомендации + тестирование и анализ матрицы"""

    def __init__(self, parent):
        global data, synthetic_data

        self.parent = parent

        if not {"user_id", "item_id", "rating"}.issubset(data.columns):
            messagebox.showerror(
                "Ошибка",
                "Для рекомендаций нужны столбцы: user_id, item_id, rating."
            )
            return

        self.real = data.copy()
        self.synth = synthetic_data.copy()

        self.window = tk.Toplevel(self.parent)
        self.window.title("Рекомендации")
        self.window.configure(bg=BG_MAIN)
        center_window(self.window, 820, 620)
        self.window.grab_set()

        self.build_ui()

    def build_ui(self):
        Label(
            self.window,
            text="Модуль рекомендаций",
            font=("Times New Roman", 18, "bold"),
            bg=BG_MAIN
        ).place(x=260, y=10)

        Label(self.window, text="ID пользователя:", bg=BG_MAIN,
              font=("Times New Roman", 12)).place(x=20, y=70)
        self.entry_uid = Entry(self.window, width=10)
        self.entry_uid.place(x=150, y=72)

        Label(self.window, text="Топ-N:", bg=BG_MAIN,
              font=("Times New Roman", 12)).place(x=20, y=100)
        self.entry_n = Entry(self.window, width=10)
        self.entry_n.insert(0, "10")
        self.entry_n.place(x=150, y=102)

        self.use_synth_var = tk.IntVar(value=1)
        tk.Checkbutton(
            self.window,
            text="Использовать синтетические данные",
            variable=self.use_synth_var,
            bg=BG_MAIN
        ).place(x=20, y=130)

        Button(
            self.window,
            text="Получить рекомендации",
            bg=BTN_BG,
            font=("Times New Roman", 12),
            command=self.recommend
        ).place(x=350, y=95)

        Button(
            self.window,
            text="Оценить качество (Coverage / Precision / Recall)",
            bg=BTN_BG,
            font=("Times New Roman", 11),
            command=self.evaluate_quality
        ).place(x=350, y=135)

        self.status = Label(
            self.window,
            text="Статус: ожидание",
            bg=BG_MAIN,
            fg="blue",
            font=("Times New Roman", 11)
        )
        self.status.place(x=20, y=180)

        container = tk.Frame(self.window, bg="white")
        container.place(x=20, y=220, width=780, height=360)

        self.canvas = tk.Canvas(container, bg="white")
        self.scroll_y = tk.Scrollbar(container, orient="vertical", command=self.canvas.yview)
        self.scroll_x = tk.Scrollbar(container, orient="horizontal", command=self.canvas.xview)

        self.canvas.configure(yscrollcommand=self.scroll_y.set, xscrollcommand=self.scroll_x.set)
        self.scroll_y.pack(side="right", fill="y")
        self.scroll_x.pack(side="bottom", fill="x")
        self.canvas.pack(side="left", expand=True, fill="both")

        self.table = tk.Frame(self.canvas, bg="white")
        self.canvas.create_window((0, 0), window=self.table, anchor="nw")
        self.table.bind("<Configure>", lambda e: self.canvas.config(scrollregion=self.canvas.bbox("all")))

    def combined_df(self):
        df = self.real.copy()
        if (
            self.use_synth_var.get() == 1 and
            not self.synth.empty and
            {"user_id", "item_id", "rating"}.issubset(self.synth.columns)
        ):
            df = pd.concat([df, self.synth], ignore_index=True)
        return df

    def recommend(self):
        try:
            uid = int(self.entry_uid.get())
            topn = int(self.entry_n.get())
        except:
            messagebox.showerror("Ошибка", "Некорректный ввод.")
            return

        df = self.combined_df()
        if df.empty:
            messagebox.showerror("Ошибка", "Недостаточно данных.")
            return

        self.status.config(text="Статус: расчёт...", fg="red")
        self.window.update_idletasks()

        recs = self.recommend_user(df, uid, topn)

        self.draw_recs(recs)
        self.status.config(text=f"Готово: {len(recs)} рекомендаций", fg="green")

    def recommend_user(self, df, uid, topn):
        pivot = df.pivot_table(
            index="user_id",
            columns="item_id",
            values="rating",
            aggfunc="mean"
        )

        if uid not in pivot.index:
            return self.global_top(df, topn)

        target = pivot.loc[uid].values.astype(float)
        sims = []

        for other_uid in pivot.index:
            if other_uid == uid:
                continue

            other = pivot.loc[other_uid].values.astype(float)
            mask = ~np.isnan(target) & ~np.isnan(other)
            if mask.sum() == 0:
                continue

            v1, v2 = target[mask], other[mask]
            if norm(v1) == 0 or norm(v2) == 0:
                continue

            sim = float(np.dot(v1, v2) / (norm(v1) * norm(v2)))
            if sim > 0:
                sims.append((other_uid, sim))

        if not sims:
            return self.global_top(df, topn)

        sims.sort(key=lambda x: x[1], reverse=True)
        best_user, _ = sims[0]

        target_items = set(df[df.user_id == uid].item_id)
        best_df = df[(df.user_id == best_user) & (~df.item_id.isin(target_items))]

        if best_df.empty:
            return self.global_top(df, topn)

        g = best_df.groupby("item_id")["rating"].mean().reset_index()
        g = g.sort_values("rating", ascending=False).head(topn)
        return list(zip(g.item_id, g.rating))

    def global_top(self, df, topn):
        g = df.groupby("item_id")["rating"].mean().reset_index()
        g = g.sort_values("rating", ascending=False).head(topn)
        return list(zip(g.item_id, g.rating))

    def draw_recs(self, recs):
        for w in self.table.winfo_children():
            w.destroy()

        if not recs:
            Label(
                self.table,
                text="Нет рекомендаций.",
                font=("Times New Roman", 12)
            ).grid(row=0, column=0, pady=20)
            return

        headers = ["item_id", "score"]
        for j, h in enumerate(headers):
            tk.Label(
                self.table,
                text=h,
                bg="#d9d9d9",
                font=("Consolas", 12, "bold"),
                relief="solid",
                padx=4,
                pady=2
            ).grid(row=0, column=j, sticky="nsew")

        for i, (item, score) in enumerate(recs):
            tk.Label(
                self.table,
                text=item,
                font=("Consolas", 11),
                relief="solid",
                padx=4,
                pady=2
            ).grid(row=i + 1, column=0, sticky="nsew")

            tk.Label(
                self.table,
                text=f"{score:.3f}",
                font=("Consolas", 11),
                relief="solid",
                padx=4,
                pady=2
            ).grid(row=i + 1, column=1, sticky="nsew")

    def evaluate_quality(self):
        """Coverage / Precision / Recall + анализ матрицы"""
        if self.real.empty:
            messagebox.showerror("Ошибка", "Нет данных для тестирования.")
            return

        try:
            k = int(self.entry_n.get())
        except:
            k = 10

        def rec_func(df_train, uid, topn):
            return self.recommend_user(df_train, uid, topn)

        rec_results = evaluate_system(self.real, self.synth, rec_func, k=k)
        matrix_results = analyze_matrices(self.real, self.synth)

        text = (
            "=== МЕТРИКИ РЕКОМЕНДАТЕЛЬНОЙ СИСТЕМЫ ===\n"
            f"Coverage без синтетики: {rec_results['Coverage_real']:.3f}\n"
            f"Coverage с синтетикой:  {rec_results['Coverage_synth']:.3f}\n\n"
            f"Precision@{k} без синтетики: {rec_results['Precision_real']:.3f}\n"
            f"Precision@{k} с синтетикой:  {rec_results['Precision_synth']:.3f}\n\n"
            f"Recall@{k} без синтетики: {rec_results['Recall_real']:.3f}\n"
            f"Recall@{k} с синтетикой:  {rec_results['Recall_synth']:.3f}\n\n"
            "=== АНАЛИЗ МАТРИЦЫ ВЗАИМОДЕЙСТВИЙ ===\n"
            f"Плотность матрицы без синтетики: {matrix_results['Density_real']:.5f}\n"
            f"Плотность матрицы с синтетикой:  {matrix_results['Density_synth']:.5f}\n\n"
            f"Холодных пользователей без синтетики: {matrix_results['Cold_users_real']}\n"
            f"Холодных пользователей с синтетикой:  {matrix_results['Cold_users_synth']}\n\n"
            f"Среднее пересечение предпочтений без синтетики: {matrix_results['Overlap_real']:.5f}\n"
            f"Среднее пересечение предпочтений с синтетикой:  {matrix_results['Overlap_synth']:.5f}\n"
        )

        messagebox.showinfo("Результаты тестирования", text)

        plot_test_metrics(rec_results)
        plot_matrix_analysis(matrix_results)


# =================== ТЕСТИРОВАНИЕ ===================

def coverage_at_k(recommend_func, df_train, k=10):
    all_items = set(df_train["item_id"].unique())
    recommended_items = set()
    for uid in df_train["user_id"].unique():
        recs = recommend_func(df_train, uid, k)
        for item_id, _ in recs:
            recommended_items.add(item_id)
    return len(recommended_items) / len(all_items) if all_items else 0.0


def precision_at_k(recommend_func, df_train, df_test, k=10):
    users = df_test["user_id"].unique()
    total_recommended = total_relevant_recommended = 0

    for uid in users:
        recs = recommend_func(df_train, uid, k)
        rec_items = {item for item, _ in recs}
        true_items = set(df_test[(df_test.user_id == uid) & (df_test.rating >= 4)].item_id)

        total_recommended += len(rec_items)
        total_relevant_recommended += len(rec_items & true_items)

    return total_relevant_recommended / total_recommended if total_recommended else 0.0


def recall_at_k(recommend_func, df_train, df_test, k=10):
    users = df_test["user_id"].unique()
    total_relevant_true = total_relevant_recommended = 0

    for uid in users:
        recs = recommend_func(df_train, uid, k)
        rec_items = {item for item, _ in recs}
        true_items = set(df_test[(df_test.user_id == uid) & (df_test.rating >= 4)].item_id)

        total_relevant_true += len(true_items)
        total_relevant_recommended += len(rec_items & true_items)

    return total_relevant_recommended / total_relevant_true if total_relevant_true else 0.0


def matrix_density(df):
    users = df["user_id"].nunique()
    items = df["item_id"].nunique()
    if users == 0 or items == 0:
        return 0.0
    return len(df) / (users * items)


def cold_user_count(df):
    counts = df.groupby("user_id")["item_id"].count()
    return (counts < 2).sum()


def user_item_overlap(df):
    users = df["user_id"].unique()
    item_sets = {u: set(df[df.user_id == u]["item_id"]) for u in users}

    overlaps = []
    user_list = list(users)

    for i in range(len(user_list)):
        for j in range(i + 1, len(user_list)):
            inter = len(item_sets[user_list[i]].intersection(item_sets[user_list[j]]))
            overlaps.append(inter)

    return float(np.mean(overlaps)) if overlaps else 0.0


def analyze_matrices(real_df, synthetic_df):
    density_real = matrix_density(real_df)
    cold_real = cold_user_count(real_df)
    overlap_real = user_item_overlap(real_df)

    if synthetic_df is not None and len(synthetic_df) > 0:
        df_plus = pd.concat([real_df, synthetic_df], ignore_index=True)
    else:
        df_plus = real_df.copy()

    density_synth = matrix_density(df_plus)
    cold_synth = cold_user_count(df_plus)
    overlap_synth = user_item_overlap(df_plus)

    return {
        "Density_real": density_real,
        "Density_synth": density_synth,
        "Cold_users_real": cold_real,
        "Cold_users_synth": cold_synth,
        "Overlap_real": overlap_real,
        "Overlap_synth": overlap_synth
    }


def evaluate_system(real_df, synthetic_df, recommend_func, k=10):
    df_test = real_df.sample(frac=0.2, random_state=42)
    df_train = real_df.drop(df_test.index)

    cov_r = coverage_at_k(recommend_func, df_train, k)
    prec_r = precision_at_k(recommend_func, df_train, df_test, k)
    rec_r = recall_at_k(recommend_func, df_train, df_test, k)

    if synthetic_df is not None and len(synthetic_df) > 0:
        df_train_plus = pd.concat([df_train, synthetic_df], ignore_index=True)
    else:
        df_train_plus = df_train.copy()

    cov_s = coverage_at_k(recommend_func, df_train_plus, k)
    prec_s = precision_at_k(recommend_func, df_train_plus, df_test, k)
    rec_s = recall_at_k(recommend_func, df_train_plus, df_test, k)

    return {
        "Coverage_real": cov_r,
        "Coverage_synth": cov_s,
        "Precision_real": prec_r,
        "Precision_synth": prec_s,
        "Recall_real": rec_r,
        "Recall_synth": rec_s
    }


def plot_test_metrics(results):
    labels = ["Coverage", "Precision@K", "Recall@K"]
    real = [
        results["Coverage_real"],
        results["Precision_real"],
        results["Recall_real"]
    ]
    synth = [
        results["Coverage_synth"],
        results["Precision_synth"],
        results["Recall_synth"]
    ]

    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(9, 6))
    plt.bar(x - width / 2, real, width, label="Без синтетики")
    plt.bar(x + width / 2, synth, width, label="С синтетикой")

    plt.title("Сравнение метрик качества рекомендаций\n(до и после использования GAN-синтетики)")
    plt.xticks(x, labels)
    plt.ylabel("Значение")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()


def plot_matrix_analysis(results):
    labels = ["Density", "Avg Overlap", "Cold Users"]
    real = [
        results["Density_real"],
        results["Overlap_real"],
        results["Cold_users_real"]
    ]
    synth = [
        results["Density_synth"],
        results["Overlap_synth"],
        results["Cold_users_synth"]
    ]

    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(10, 6))
    plt.bar(x - width / 2, real, width, label="Без синтетики")
    plt.bar(x + width / 2, synth, width, label="С синтетикой")

    plt.xticks(x, labels)
    plt.title("Анализ матрицы взаимодействий (до/после GAN)")
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    MainApp()
