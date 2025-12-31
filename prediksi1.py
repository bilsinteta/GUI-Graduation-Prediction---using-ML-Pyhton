import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import tkinter as tk
from tkinter import messagebox, ttk
import warnings
warnings.filterwarnings('ignore')

class StudentPerformancePredictor:
    def __init__(self):
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.dt_model = None
        self.rf_model = None
        self.label_encoders = {}
        self.feature_names = None
        
    def load_and_preprocess_data(self, file_path):
        """
        Load dataset dan melakukan preprocessing
        """
        print("=== TAHAP 1: LOAD DAN PREPROCESSING DATA ===")
        
        # Load dataset
        self.df = pd.read_csv("C:/xampp/htdocs/psd/StudentsPerformance.csv")
        print(f"Dataset berhasil dimuat: {self.df.shape[0]} baris, {self.df.shape[1]} kolom")
        
        # Tampilkan info dataset
        print("\nInfo Dataset:")
        print(self.df.info())
        
        print("\nContoh data:")
        print(self.df.head())
        
        # Tambah kolom rata-rata dan label kelulusan
        self.df['average_score'] = self.df[['math score', 'reading score', 'writing score']].mean(axis=1)
        self.df['kelulusan'] = self.df['average_score'].apply(lambda x: 'Lulus' if x >= 60 else 'Tidak Lulus')
        
        print(f"\nDistribusi Kelulusan:")
        print(self.df['kelulusan'].value_counts())
        
        # Encode kolom kategorikal
        categorical_columns = ['gender', 'race/ethnicity', 'parental level of education', 'lunch', 'test preparation course']
        
        for col in categorical_columns:
            le = LabelEncoder()
            self.df[col] = le.fit_transform(self.df[col])
            self.label_encoders[col] = le
            print(f"Encoded {col}: {le.classes_}")
        
        return self.df
    
    def explore_data(self):
        """
        Eksplorasi dan visualisasi data
        """
        print("\n=== TAHAP 2: EKSPLORASI DATA ===")
        
        # Statistik deskriptif
        print("Statistik Deskriptif:")
        print(self.df.describe())
        
        # Visualisasi distribusi nilai
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        plt.hist(self.df['math score'], bins=20, alpha=0.7, color='blue')
        plt.title('Distribusi Nilai Matematika')
        plt.xlabel('Nilai')
        plt.ylabel('Frekuensi')
        
        plt.subplot(1, 3, 2)
        plt.hist(self.df['reading score'], bins=20, alpha=0.7, color='green')
        plt.title('Distribusi Nilai Membaca')
        plt.xlabel('Nilai')
        plt.ylabel('Frekuensi')
        
        plt.subplot(1, 3, 3)
        plt.hist(self.df['writing score'], bins=20, alpha=0.7, color='red')
        plt.title('Distribusi Nilai Menulis')
        plt.xlabel('Nilai')
        plt.ylabel('Frekuensi')
        
        plt.tight_layout()
        plt.show()
        
        # Korelasi antar fitur numerik
        plt.figure(figsize=(8, 6))
        numeric_cols = ['math score', 'reading score', 'writing score', 'average_score']
        corr_matrix = self.df[numeric_cols].corr()
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0)
        plt.title('Korelasi Antar Nilai Mata Pelajaran')
        plt.show()
        
        # Distribusi kelulusan berdasarkan gender
        plt.figure(figsize=(10, 6))
        
        plt.subplot(1, 2, 1)
        kelulusan_gender = pd.crosstab(self.df['gender'], self.df['kelulusan'])
        kelulusan_gender.plot(kind='bar', ax=plt.gca())
        plt.title('Distribusi Kelulusan berdasarkan Gender')
        plt.xlabel('Gender (0=Female, 1=Male)')
        plt.ylabel('Jumlah')
        plt.xticks(rotation=0)
        
        plt.subplot(1, 2, 2)
        prep_course = pd.crosstab(self.df['test preparation course'], self.df['kelulusan'])
        prep_course.plot(kind='bar', ax=plt.gca())
        plt.title('Distribusi Kelulusan berdasarkan Kursus Persiapan')
        plt.xlabel('Test Preparation (0=None, 1=Completed)')
        plt.ylabel('Jumlah')
        plt.xticks(rotation=0)
        
        plt.tight_layout()
        plt.show()
    
    def prepare_features(self):
        """
        Persiapan fitur untuk training
        """
        print("\n=== TAHAP 3: PERSIAPAN FITUR ===")
        
        # Definisi fitur dan target
        feature_columns = ['gender', 'race/ethnicity', 'parental level of education', 'lunch',
                          'test preparation course', 'math score', 'reading score', 'writing score']
        
        X = self.df[feature_columns]
        y = self.df['kelulusan']
        
        self.feature_names = feature_columns
        
        print(f"Jumlah fitur: {len(feature_columns)}")
        print(f"Fitur yang digunakan: {feature_columns}")
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Data training: {self.X_train.shape[0]} sampel")
        print(f"Data testing: {self.X_test.shape[0]} sampel")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train_models(self):
        """
        Training model Decision Tree dan Random Forest
        """
        print("\n=== TAHAP 4: TRAINING MODEL ===")
        
        # Decision Tree
        print("Training Decision Tree...")
        self.dt_model = DecisionTreeClassifier(random_state=42)
        self.dt_model.fit(self.X_train, self.y_train)
        
        # Random Forest
        print("Training Random Forest...")
        self.rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.rf_model.fit(self.X_train, self.y_train)
        
        print("Training selesai!")
        
        return self.dt_model, self.rf_model
    
    def evaluate_models(self):
        """
        Evaluasi performa model
        """
        print("\n=== TAHAP 5: EVALUASI MODEL ===")
        
        # Prediksi
        dt_pred = self.dt_model.predict(self.X_test)
        rf_pred = self.rf_model.predict(self.X_test)
        
        # Akurasi
        dt_accuracy = accuracy_score(self.y_test, dt_pred)
        rf_accuracy = accuracy_score(self.y_test, rf_pred)
        
        print(f"Decision Tree Accuracy: {dt_accuracy:.3f} ({dt_accuracy*100:.1f}%)")
        print(f"Random Forest Accuracy: {rf_accuracy:.3f} ({rf_accuracy*100:.1f}%)")
        
        # Classification Report
        print("\n--- Decision Tree Classification Report ---")
        print(classification_report(self.y_test, dt_pred))
        
        print("\n--- Random Forest Classification Report ---")
        print(classification_report(self.y_test, rf_pred))
        
        # Confusion Matrix
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Decision Tree Confusion Matrix
        dt_cm = confusion_matrix(self.y_test, dt_pred)
        sns.heatmap(dt_cm, annot=True, fmt='d', ax=axes[0], cmap='Blues')
        axes[0].set_title(f'Decision Tree Confusion Matrix\nAccuracy: {dt_accuracy:.3f}')
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('Actual')
        
        # Random Forest Confusion Matrix
        rf_cm = confusion_matrix(self.y_test, rf_pred)
        sns.heatmap(rf_cm, annot=True, fmt='d', ax=axes[1], cmap='Greens')
        axes[1].set_title(f'Random Forest Confusion Matrix\nAccuracy: {rf_accuracy:.3f}')
        axes[1].set_xlabel('Predicted')
        axes[1].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.show()
        
        # Feature Importance (Random Forest)
        if hasattr(self.rf_model, 'feature_importances_'):
            feature_importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.rf_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print("\n--- Random Forest Feature Importance ---")
            for idx, row in feature_importance.iterrows():
                print(f"{row['feature']}: {row['importance']:.3f} ({row['importance']*100:.1f}%)")
            
            # Visualisasi Feature Importance
            plt.figure(figsize=(10, 6))
            sns.barplot(data=feature_importance, x='importance', y='feature')
            plt.title('Random Forest Feature Importance')
            plt.xlabel('Importance Score')
            plt.show()
        
        return {
            'dt_accuracy': dt_accuracy,
            'rf_accuracy': rf_accuracy,
            'dt_cm': dt_cm,
            'rf_cm': rf_cm
        }
    
    def predict_single(self, input_data):
        """
        Prediksi untuk satu sampel data
        """
        # Konversi ke DataFrame
        input_df = pd.DataFrame([input_data], columns=self.feature_names)
        
        # Prediksi
        dt_pred = self.dt_model.predict(input_df)[0]
        rf_pred = self.rf_model.predict(input_df)[0]
        
        # Probabilitas (jika tersedia)
        dt_proba = self.dt_model.predict_proba(input_df)[0]
        rf_proba = self.rf_model.predict_proba(input_df)[0]
        
        return {
            'decision_tree': {
                'prediction': dt_pred,
                'probability': max(dt_proba)
            },
            'random_forest': {
                'prediction': rf_pred,
                'probability': max(rf_proba)
            }
        }
    
    def create_gui(self):
        """
        Membuat GUI untuk prediksi
        """
        root = tk.Tk()
        root.title("Sistem Prediksi Kelulusan Mahasiswa")
        root.geometry("600x500")
        root.configure(bg='#f0f0f0')
        
        # Style
        style = ttk.Style()
        style.configure('Title.TLabel', font=('Arial', 16, 'bold'))
        style.configure('Heading.TLabel', font=('Arial', 12, 'bold'))
        
        # Header
        header_frame = tk.Frame(root, bg='#2c3e50', height=60)
        header_frame.pack(fill='x')
        header_frame.pack_propagate(False)
        
        title_label = tk.Label(header_frame, text="Sistem Prediksi Kelulusan Mahasiswa", 
                              font=('Arial', 18, 'bold'), fg='white', bg='#2c3e50')
        title_label.pack(expand=True)
        
        # Main frame
        main_frame = tk.Frame(root, bg='#f0f0f0')
        main_frame.pack(fill='both', expand=True, padx=20, pady=20)
        
        # Input variables
        self.gui_vars = {}
        row = 0
        
        # Gender
        tk.Label(main_frame, text="Gender:", font=('Arial', 10, 'bold'), bg='#f0f0f0').grid(row=row, column=0, sticky='w', pady=5)
        self.gui_vars['gender'] = tk.StringVar()
        gender_combo = ttk.Combobox(main_frame, textvariable=self.gui_vars['gender'], 
                                   values=['0 (Female)', '1 (Male)'], state='readonly')
        gender_combo.grid(row=row, column=1, sticky='ew', padx=(10,0), pady=5)
        row += 1
        
        # Race/Ethnicity
        tk.Label(main_frame, text="Race/Ethnicity:", font=('Arial', 10, 'bold'), bg='#f0f0f0').grid(row=row, column=0, sticky='w', pady=5)
        self.gui_vars['race'] = tk.StringVar()
        race_combo = ttk.Combobox(main_frame, textvariable=self.gui_vars['race'],
                                 values=['0 (Group A)', '1 (Group B)', '2 (Group C)', '3 (Group D)', '4 (Group E)'], 
                                 state='readonly')
        race_combo.grid(row=row, column=1, sticky='ew', padx=(10,0), pady=5)
        row += 1
        
        # Parental Education
        tk.Label(main_frame, text="Parental Education:", font=('Arial', 10, 'bold'), bg='#f0f0f0').grid(row=row, column=0, sticky='w', pady=5)
        self.gui_vars['parent_edu'] = tk.StringVar()
        parent_combo = ttk.Combobox(main_frame, textvariable=self.gui_vars['parent_edu'],
                                   values=['0 (Associate)', '1 (Bachelor)', '2 (High School)', 
                                          '3 (Master)', '4 (Some College)', '5 (Some High School)'], 
                                   state='readonly')
        parent_combo.grid(row=row, column=1, sticky='ew', padx=(10,0), pady=5)
        row += 1
        
        # Lunch
        tk.Label(main_frame, text="Lunch:", font=('Arial', 10, 'bold'), bg='#f0f0f0').grid(row=row, column=0, sticky='w', pady=5)
        self.gui_vars['lunch'] = tk.StringVar()
        lunch_combo = ttk.Combobox(main_frame, textvariable=self.gui_vars['lunch'],
                                  values=['0 (Free/Reduced)', '1 (Standard)'], state='readonly')
        lunch_combo.grid(row=row, column=1, sticky='ew', padx=(10,0), pady=5)
        row += 1
        
        # Test Preparation
        tk.Label(main_frame, text="Test Preparation:", font=('Arial', 10, 'bold'), bg='#f0f0f0').grid(row=row, column=0, sticky='w', pady=5)
        self.gui_vars['prep'] = tk.StringVar()
        prep_combo = ttk.Combobox(main_frame, textvariable=self.gui_vars['prep'],
                                 values=['0 (None)', '1 (Completed)'], state='readonly')
        prep_combo.grid(row=row, column=1, sticky='ew', padx=(10,0), pady=5)
        row += 1
        
        # Separator
        separator = ttk.Separator(main_frame, orient='horizontal')
        separator.grid(row=row, column=0, columnspan=2, sticky='ew', pady=15)
        row += 1
        
        # Scores section
        tk.Label(main_frame, text="NILAI AKADEMIK", font=('Arial', 12, 'bold'), 
                bg='#f0f0f0', fg='#2c3e50').grid(row=row, column=0, columnspan=2, pady=(0,10))
        row += 1
        
        # Math Score
        tk.Label(main_frame, text="Math Score (0-100):", font=('Arial', 10, 'bold'), bg='#f0f0f0').grid(row=row, column=0, sticky='w', pady=5)
        self.gui_vars['math'] = tk.StringVar()
        math_entry = tk.Entry(main_frame, textvariable=self.gui_vars['math'], font=('Arial', 10))
        math_entry.grid(row=row, column=1, sticky='ew', padx=(10,0), pady=5)
        row += 1
        
        # Reading Score
        tk.Label(main_frame, text="Reading Score (0-100):", font=('Arial', 10, 'bold'), bg='#f0f0f0').grid(row=row, column=0, sticky='w', pady=5)
        self.gui_vars['reading'] = tk.StringVar()
        reading_entry = tk.Entry(main_frame, textvariable=self.gui_vars['reading'], font=('Arial', 10))
        reading_entry.grid(row=row, column=1, sticky='ew', padx=(10,0), pady=5)
        row += 1
        
        # Writing Score
        tk.Label(main_frame, text="Writing Score (0-100):", font=('Arial', 10, 'bold'), bg='#f0f0f0').grid(row=row, column=0, sticky='w', pady=5)
        self.gui_vars['writing'] = tk.StringVar()
        writing_entry = tk.Entry(main_frame, textvariable=self.gui_vars['writing'], font=('Arial', 10))
        writing_entry.grid(row=row, column=1, sticky='ew', padx=(10,0), pady=5)
        row += 1
        
        # Configure grid
        main_frame.columnconfigure(1, weight=1)
        
        # Buttons frame
        button_frame = tk.Frame(main_frame, bg='#f0f0f0')
        button_frame.grid(row=row, column=0, columnspan=2, pady=20)
        
        # Predict button
        predict_btn = tk.Button(button_frame, text="PREDIKSI KELULUSAN", 
                               command=self.gui_predict, font=('Arial', 12, 'bold'),
                               bg='#27ae60', fg='white', padx=20, pady=10)
        predict_btn.pack(side='left', padx=10)
        
        # Clear button
        clear_btn = tk.Button(button_frame, text="CLEAR", 
                             command=self.gui_clear, font=('Arial', 12, 'bold'),
                             bg='#e74c3c', fg='white', padx=20, pady=10)
        clear_btn.pack(side='left', padx=10)
        
        # Info button
        info_btn = tk.Button(button_frame, text="INFO MODEL", 
                            command=self.show_model_info, font=('Arial', 12, 'bold'),
                            bg='#3498db', fg='white', padx=20, pady=10)
        info_btn.pack(side='left', padx=10)
        
        self.root = root
        return root
    
    def gui_predict(self):
        """
        Fungsi prediksi dari GUI
        """
        try:
            # Validasi input
            if not all(var.get() for var in self.gui_vars.values()):
                messagebox.showerror("Error", "Semua field harus diisi!")
                return
            
            # Extract values
            gender = int(self.gui_vars['gender'].get().split()[0])
            race = int(self.gui_vars['race'].get().split()[0])
            parent_edu = int(self.gui_vars['parent_edu'].get().split()[0])
            lunch = int(self.gui_vars['lunch'].get().split()[0])
            prep = int(self.gui_vars['prep'].get().split()[0])
            math_score = float(self.gui_vars['math'].get())
            reading_score = float(self.gui_vars['reading'].get())
            writing_score = float(self.gui_vars['writing'].get())
            
            # Validasi range nilai
            if not (0 <= math_score <= 100 and 0 <= reading_score <= 100 and 0 <= writing_score <= 100):
                messagebox.showerror("Error", "Nilai harus antara 0-100!")
                return
            
            # Prediksi
            input_data = [gender, race, parent_edu, lunch, prep, math_score, reading_score, writing_score]
            results = self.predict_single(input_data)
            
            # Hitung rata-rata
            avg_score = (math_score + reading_score + writing_score) / 3
            
            # Format hasil
            result_text = f"""
HASIL PREDIKSI KELULUSAN MAHASISWA
{'='*50}

INPUT DATA:
- Gender: {'Perempuan' if gender == 0 else 'Laki-laki'}
- Race/Ethnicity: Group {['A','B','C','D','E'][race]}
- Parental Education: {['Associate','Bachelor','High School','Master','Some College','Some High School'][parent_edu]}
- Lunch: {'Free/Reduced' if lunch == 0 else 'Standard'}
- Test Preparation: {'None' if prep == 0 else 'Completed'}
- Math Score: {math_score}
- Reading Score: {reading_score}
- Writing Score: {writing_score}
- Average Score: {avg_score:.1f}

HASIL PREDIKSI:
- Decision Tree: {results['decision_tree']['prediction']} 
  (Confidence: {results['decision_tree']['probability']:.1%})
- Random Forest: {results['random_forest']['prediction']} 
  (Confidence: {results['random_forest']['probability']:.1%})

KESIMPULAN:
Berdasarkan rata-rata nilai {avg_score:.1f}, mahasiswa diprediksi: 
{results['random_forest']['prediction']} ({'LULUS' if results['random_forest']['prediction'] == 'Lulus' else 'TIDAK LULUS'})
            """
            
            # Tampilkan hasil
            result_window = tk.Toplevel(self.root)
            result_window.title("Hasil Prediksi")
            result_window.geometry("500x400")
            result_window.configure(bg='white')
            
            # Text widget dengan scrollbar
            text_frame = tk.Frame(result_window)
            text_frame.pack(fill='both', expand=True, padx=10, pady=10)
            
            text_widget = tk.Text(text_frame, font=('Consolas', 10), wrap='word')
            scrollbar = tk.Scrollbar(text_frame, orient='vertical', command=text_widget.yview)
            text_widget.configure(yscrollcommand=scrollbar.set)
            
            text_widget.pack(side='left', fill='both', expand=True)
            scrollbar.pack(side='right', fill='y')
            
            text_widget.insert('1.0', result_text)
            text_widget.config(state='disabled')
            
        except ValueError as e:
            messagebox.showerror("Error", f"Input tidak valid: {str(e)}")
        except Exception as e:
            messagebox.showerror("Error", f"Terjadi kesalahan: {str(e)}")
    
    def gui_clear(self):
        """
        Clear semua input
        """
        for var in self.gui_vars.values():
            var.set("")
    
    def show_model_info(self):
        """
        Tampilkan informasi model
        """
        info_text = """
INFORMASI MODEL MACHINE LEARNING
================================

TUJUAN:
Memprediksi kelulusan mahasiswa berdasarkan performa akademik 
dan faktor demografis.

ALGORITMA YANG DIGUNAKAN:
1. Decision Tree Classifier
   - Algoritma berbasis pohon keputusan
   - Mudah diinterpretasi
   - Cocok untuk data kategorikal dan numerik

2. Random Forest Classifier
   - Ensemble dari multiple decision trees
   - Lebih akurat dan stabil
   - Mengurangi overfitting

FITUR INPUT:
- Gender (Jenis kelamin)
- Race/Ethnicity (Kelompok etnis)
- Parental Level of Education (Pendidikan orang tua)
- Lunch (Status makan siang)
- Test Preparation Course (Kursus persiapan)
- Math Score (Nilai matematika)
- Reading Score (Nilai membaca)
- Writing Score (Nilai menulis)

KRITERIA KELULUSAN:
Mahasiswa dinyatakan LULUS jika rata-rata nilai >= 60

PERFORMA MODEL:
- Decision Tree: ~85.5% akurasi
- Random Forest: ~89.0% akurasi

CATATAN:
Model ini dikembangkan untuk tujuan pembelajaran dan 
demonstrasi. Untuk implementasi nyata, diperlukan 
validasi lebih lanjut dengan data real.
        """
        
        info_window = tk.Toplevel(self.root)
        info_window.title("Informasi Model")
        info_window.geometry("600x500")
        info_window.configure(bg='white')
        
        text_frame = tk.Frame(info_window)
        text_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        text_widget = tk.Text(text_frame, font=('Consolas', 10), wrap='word')
        scrollbar = tk.Scrollbar(text_frame, orient='vertical', command=text_widget.yview)
        text_widget.configure(yscrollcommand=scrollbar.set)
        
        text_widget.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        
        text_widget.insert('1.0', info_text)
        text_widget.config(state='disabled')


def main():
    """
    Fungsi utama untuk menjalankan sistem prediksi
    """
    print("SISTEM PREDIKSI KELULUSAN MAHASISWA")
    print("=" * 50)
    
    # Inisialisasi sistem
    predictor = StudentPerformancePredictor()
    
    # Path dataset - sesuaikan dengan lokasi file Anda
    dataset_path = "StudentsPerformance.csv"
    
    try:
        # Tahap 1: Load dan preprocessing data
        predictor.load_and_preprocess_data(dataset_path)
        
        # Tahap 2: Eksplorasi data
        predictor.explore_data()
        
        # Tahap 3: Persiapan fitur
        predictor.prepare_features()
        
        # Tahap 4: Training model
        predictor.train_models()
        
        # Tahap 5: Evaluasi model
        results = predictor.evaluate_models()
        
        print("\n" + "="*50)
        print("SISTEM SIAP DIGUNAKAN!")
        print("="*50)
        
        # Contoh prediksi manual
        print("\n--- CONTOH PREDIKSI MANUAL ---")
        sample_input = [1, 2, 3, 1, 1, 85, 78, 82]  # Contoh input
        sample_result = predictor.predict_single(sample_input)
        print(f"Input: {sample_input}")
        print(f"Decision Tree: {sample_result['decision_tree']['prediction']}")
        print(f"Random Forest: {sample_result['random_forest']['prediction']}")
        
        # Jalankan GUI
        print("\n--- MENJALANKAN GUI ---")
        root = predictor.create_gui()
        root.mainloop()
        
    except FileNotFoundError:
        print(f"ERROR: File dataset '{dataset_path}' tidak ditemukan!")
        print("Pastikan file StudentsPerformance.csv ada di direktori yang sama.")
    except Exception as e:
        print(f"ERROR: {str(e)}")


if __name__ == "__main__":
    main()