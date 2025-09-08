import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.cluster import AgglomerativeClustering
from sklearn.model_selection import train_test_split
from sklearn_extra.cluster import KMedoids
from scipy.cluster.hierarchy import dendrogram, linkage
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import os

class DataMiningApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Customer Preference Analysis - FoodMart")
        self.root.geometry("1200x800")

        # Set background image
        background_path = r"D:\\python DM\\project final\\417663.jpg"
        if os.path.exists(background_path):
            bg_image = Image.open(background_path)
            bg_photo = ImageTk.PhotoImage(bg_image.resize((1200, 800)))
            self.bg_label = tk.Label(root, image=bg_photo)
            self.bg_label.image = bg_photo
            self.bg_label.place(x=0, y=0, relwidth=1, relheight=1)

        self.data = None
        self.cleaned_data = None
        self.prepared_data = None
        self.X_train = None
        self.X_test = None
        self.linkage_method = tk.StringVar(value="ward")
        self.cluster_count = tk.IntVar(value=3)

        self.setup_gui()

    def setup_gui(self):
        frame = tk.Frame(self.root, bg="#e6f2ff")
        frame.place(x=10, y=10)

        style = ttk.Style()
        style.configure("TButton", padding=6, relief="flat", background="#3399ff", foreground="black", font=('Arial', 10, 'bold'))

        ttk.Button(frame, text="Load Data", command=self.load_data).grid(row=0, column=0, padx=5, pady=5)
        ttk.Button(frame, text="Clean Data", command=self.clean_data).grid(row=0, column=1, padx=5, pady=5)
        ttk.Button(frame, text="Prepare Data", command=self.prepare_data).grid(row=0, column=2, padx=5, pady=5)

        ttk.Label(frame, text="# Clusters:").grid(row=0, column=3)
        ttk.Entry(frame, textvariable=self.cluster_count, width=5).grid(row=0, column=4)

        ttk.Button(frame, text="Agglomerative Clusters", command=self.select_clusters).grid(row=0, column=5, padx=5)
        ttk.Button(frame, text="K-Medoids Clusters", command=self.kmedoids_clusters).grid(row=0, column=6, padx=5)

        ttk.Button(frame, text="Evaluate Clusters", command=self.evaluate_clusters).grid(row=1, column=0, padx=5)

        ttk.Label(frame, text="Linkage:").grid(row=1, column=1)
        ttk.OptionMenu(frame, self.linkage_method, "ward", "ward", "single", "complete", "average").grid(row=1, column=2)
        ttk.Button(frame, text="Dendrogram", command=self.show_dendrograms).grid(row=1, column=3, padx=5)

        ttk.Button(frame, text="Scatter Plots Sample", command=self.show_sample_scatters).grid(row=1, column=4, padx=5)
        ttk.Button(frame, text="Box Plots", command=self.show_boxplots).grid(row=1, column=5, padx=5)
        ttk.Button(frame, text="Correlation Heatmap", command=self.show_heatmap).grid(row=1, column=6, padx=5)

        ttk.Button(frame, text="Histograms", command=self.show_histograms).grid(row=2, column=0, padx=5)
        ttk.Button(frame, text="Sales vs Wages Boxplot", command=self.sales_vs_wages_boxplot).grid(row=2, column=1, padx=5)
        ttk.Button(frame, text="Pie Chart Sample", command=self.show_pie_chart).grid(row=2, column=2, padx=5)

        # New Button
        ttk.Button(frame, text="Split Train/Test", command=self.split_data).grid(row=2, column=3, padx=5)

        self.text = tk.Text(self.root, height=30, width=140, bg="#ffffff", font=("Courier New", 10))
        self.text.place(x=10, y=180)

    def load_data(self):
        file_path = "D:/StoresData.xlsx"
        self.data = pd.read_excel(file_path)
        self.show_data(self.data, "Loaded Data")

    def clean_data(self):
        self.cleaned_data = self.data.dropna().drop_duplicates()
        self.show_data(self.cleaned_data, "Cleaned Data")

    def prepare_data(self):
        scaler = StandardScaler()
        numeric_data = self.cleaned_data.select_dtypes(include=np.number)
        self.prepared_data = pd.DataFrame(scaler.fit_transform(numeric_data), columns=numeric_data.columns)
        self.show_data(self.prepared_data, "Prepared Data")

    def split_data(self):
        if self.prepared_data is not None:
            self.X_train, self.X_test = train_test_split(self.prepared_data, test_size=0.3, random_state=42)
            self.text.insert(tk.END, "\nData split into training and testing sets (70/30 split).\n")
        else:
            messagebox.showwarning("Warning", "Please prepare data first.")

    def select_clusters(self):
        k = self.cluster_count.get()
        data_to_use = self.X_train if self.X_train is not None else self.prepared_data
        model = AgglomerativeClustering(n_clusters=k, linkage=self.linkage_method.get())
        labels = model.fit_predict(data_to_use)
        self.cleaned_data['Agglo_Cluster'] = labels
        self.show_data(self.cleaned_data, f"Agglomerative Clustering with {k} Clusters")

    def kmedoids_clusters(self):
        k = self.cluster_count.get()
        data_to_use = self.X_train if self.X_train is not None else self.prepared_data
        kmedoids = KMedoids(n_clusters=k, random_state=0)
        kmedoids.fit(data_to_use)
        self.cleaned_data['KMedoids_Cluster'] = kmedoids.labels_
        self.show_data(self.cleaned_data, f"K-Medoids Clustering with {k} Clusters")

    def evaluate_clusters(self):
        scores = {}
        data_to_use = self.X_train if self.X_train is not None else self.prepared_data
        for k in range(2, 10):
            model = AgglomerativeClustering(n_clusters=k)
            labels = model.fit_predict(data_to_use)
            score = silhouette_score(data_to_use, labels)
            scores[k] = score

        best_k = max(scores, key=scores.get)
        self.text.insert(tk.END, f"\nBest number of clusters (Agglomerative) based on Silhouette Score: {best_k}\n")

        # Optional test evaluation
        if self.X_test is not None:
            model = AgglomerativeClustering(n_clusters=best_k)
            model.fit(data_to_use)
            test_labels = model.fit_predict(self.X_test)
            test_score = silhouette_score(self.X_test, test_labels)
            self.text.insert(tk.END, f"Silhouette Score on Test Set: {test_score:.3f}\n")

    def show_dendrograms(self):
        linked = linkage(self.prepared_data, self.linkage_method.get())
        plt.figure(figsize=(10, 7))
        dendrogram(linked, orientation='top', distance_sort='descending', show_leaf_counts=True)
        plt.title(f"Dendrogram ({self.linkage_method.get()} linkage)")
        plt.show()

    def show_sample_scatters(self):
        numeric_cols = self.prepared_data.columns
        sample = self.prepared_data.sample(n=100, random_state=42)
        for i in range(len(numeric_cols)):
            for j in range(i + 1, len(numeric_cols)):
                plt.figure(figsize=(6, 4))
                sns.scatterplot(x=sample[numeric_cols[i]], y=sample[numeric_cols[j]])
                plt.title(f"Scatter: {numeric_cols[i]} vs {numeric_cols[j]}")
                plt.tight_layout()
                plt.show()

    def show_boxplots(self):
        numeric_data = self.cleaned_data.select_dtypes(include=np.number)
        plt.figure(figsize=(12, 6))
        sns.boxplot(data=numeric_data)
        plt.title("Box Plots for Numeric Features")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

    def sales_vs_wages_boxplot(self):
        if 'Sales $m' in self.cleaned_data.columns and 'Wages $m' in self.cleaned_data.columns:
            plt.figure(figsize=(6, 4))
            sns.boxplot(x='Sales $m', y='Wages $m', data=self.cleaned_data)
            plt.title("Sales vs Wages Boxplot")
            plt.tight_layout()
            plt.show()

    def show_histograms(self):
        numeric_data = self.cleaned_data.select_dtypes(include=np.number)
        numeric_data.hist(figsize=(14, 10), bins=20, color='skyblue', edgecolor='black')
        plt.suptitle("Histograms of Numeric Features")
        plt.tight_layout()
        plt.show()

    def show_pie_chart(self):
        if 'State (Num)' in self.cleaned_data.columns:
            counts = self.cleaned_data['State (Num)'].value_counts()
            plt.figure(figsize=(6, 6))
            plt.pie(counts, labels=counts.index, autopct='%1.1f%%', startangle=140)
            plt.title("Pie Chart of States")
            plt.show()

    def show_heatmap(self):
        numeric_data = self.cleaned_data.select_dtypes(include=np.number)
        corr = numeric_data.corr()
        plt.figure(figsize=(14, 10))
        sns.heatmap(corr, annot=True, cmap='coolwarm', center=0)
        plt.title("Correlation Heatmap - Full Dataset")
        plt.tight_layout()
        plt.show()

    def show_data(self, df, title):
        self.text.delete(1.0, tk.END)
        self.text.insert(tk.END, f"{title}:\n{df.head(10)}\n")

if __name__ == "__main__":
    root = tk.Tk()
    app = DataMiningApp(root)
    root.mainloop()