## UTS KECERDASAN BUATAN
## Kelompok 9 (Hendra Parsaulian, Rafif Isdarufa Athallah, Yudha Purnama Putra)
# 🧠 Klasifikasi Ujaran Kebencian di Media Sosial Menggunakan Naïve Bayes dan TF-IDF

## 📄 Deskripsi
Proyek ini merupakan implementasi dari penelitian berjudul **"Klasifikasi Ujaran Kebencian di Media Sosial Menggunakan Algoritma Naïve Bayes dan Representasi TF-IDF"**.  
Tujuannya adalah membangun sistem otomatis untuk mendeteksi **ujaran kebencian (hate speech)** berbahasa Indonesia menggunakan algoritma *Multinomial Naïve Bayes* dengan representasi fitur *Term Frequency–Inverse Document Frequency (TF-IDF)*.

---

## ⚙️ Tahapan Penelitian
1. **Dataset:** Menggunakan dataset publik Bahasa Indonesia berlabel:
   - `0` → Tidak mengandung ujaran kebencian  
   - `1` → Mengandung ujaran kebencian  
   File tambahan: `abusive.csv` (kata kasar) dan `new_kamusalay.csv` (kamus alay).  
2. **Preprocessing:** Case folding, penghapusan tanda baca, normalisasi kata alay, dan penghapusan kata kasar.  
3. **Representasi Fitur:** Menggunakan **TF-IDF** dengan `max_features=5000` dan `ngram_range=(1,2)`.  
4. **Model:** Menggunakan algoritma *Multinomial Naïve Bayes*.  
5. **Evaluasi:** Menggunakan metrik *Accuracy, Precision, Recall,* dan *F1-Score*.  

---

## 💻 Kode Utama
```python
import pandas as pd, re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

data = pd.read_csv('data.csv', encoding='latin-1')

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

data['Tweet'] = data['Tweet'].apply(clean_text)

tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X = tfidf.fit_transform(data['Tweet'])
y = data['HS']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = MultinomialNB().fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Akurasi :", accuracy_score(y_test, y_pred))
print("Presisi :", precision_score(y_test, y_pred))
print("Recall  :", recall_score(y_test, y_pred))
print("F1-Score:", f1_score(y_test, y_pred))
