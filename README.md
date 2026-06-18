# 🦴 Yapay Zeka Destekli Kemik Kırığı Tespit Sistemi (AI CDSS)

Bu proje, ortopedi radyografilerindeki (X-Ray) kemik kırıklarını otonom olarak tespit etmek ve hekimlere "Açıklanabilir Yapay Zeka (XAI)" tabanlı bir ikinci görüş sunmak amacıyla geliştirilmiştir. 

## 🚀 Proje Özeti ve Temel Başarılar

* **Veri Stratejisi:** MURA veri seti kullanılarak, hasta bazlı veri sızıntısını önlemek amacıyla **5-Fold Stratified Group K-Fold** çapraz doğrulama yöntemiyle eğitilmiştir.
* **Ön İşleme (Görüntü İşleme):** Modelin röntgendeki damgalara veya siyah boşluklara değil, doğrudan kemiğe odaklanması için **OpenCV ile dinamik ROI (kırpma)** ve **CLAHE** algoritmaları entegre edilmiştir.
* **Açıklanabilirlik (Grad-CAM):** Modelin tahmin yaparken nereye odaklandığı ısı haritalarıyla görselleştirilerek "ezberci öğrenme" (shortcut learning) engellenmiş ve güvenilirlik artırılmıştır.
* **Performans:** Doğru ön işleme ve eğitim stratejileri sonucunda model **0.88 AUC** skoruna ulaşmıştır.
* **Human-in-the-Loop (Döngüdeki İnsan):** Sistem belirli bir olasılık eşiğinde (%30 - %70) kararsız kaldığında, otonom kararı durdurup inisiyatifi doktora bırakan güvenli bir arayüze sahiptir.

## 🛠️ Kullanılan Teknolojiler

* **Derin Öğrenme Mimarisi:** PyTorch, DenseNet121
* **Görüntü İşleme:** OpenCV (ROI & CLAHE), PIL
* **Açıklanabilir YZ:** Grad-CAM
* **Arayüz:** Gradio

## 💡 Tartışma ve Analiz

* **Literatüre Üstünlüğü:** Standart yaklaşımların aksine, **Stratified Group K-Fold** kullanarak modelin hasta verilerini ezberlemesini engelledim; bu sayede klinik olarak çok daha güvenilir sonuçlar elde ettim.
* **Hata Analizi:** Modelin hatalı kararlarını (False Positive) incelediğimde; **Grad-CAM** ısı haritaları sayesinde modelin her zaman kemiğe değil, bazen hastane damgalarına veya kenarlardaki boşluklara odaklandığını fark ettim. Bu tespit, ön işleme adımlarımı daha hassas hale getirmemi sağladı.
* **Aktarılabilirlik:** Kurmuş olduğum "Görüntü Ön İşleme + DenseNet121 + Açıklanabilir YZ" boru hattı; ufak veri seti güncellemeleriyle **beyin MR görüntülerinde tümör tespiti** veya **akciğer röntgenlerinde hastalık analizi** gibi farklı medikal problemlere de doğrudan uyarlanabilir.

## 💻 Kurulum ve Çalıştırma

Projeyi kendi bilgisayarınızda çalıştırmak için aşağıdaki adımları izleyebilirsiniz. Geliştirme ortamı olarak Python 3.11 önerilir.

1. Repoyu bilgisayarınıza klonlayın:
```bash
git clone [https://github.com/saffetdemirbilek/kemik-testi-projesi.git](https://github.com/saffetdemirbilek/kemik-testi-projesi.git)
cd kemik-testi-projesi


Sanal ortamı oluşturun ve aktif edin:
python -m venv snlortam
.\snlortam\Scripts\activate

Gerekli bağımlılıkları yükleyin:
pip install -r requirements.txt

Uygulamayı başlatın:
python app.py
