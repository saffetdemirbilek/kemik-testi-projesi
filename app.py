import gradio as gr
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# MODEL VE CİHAZ AYARLARI
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Eğitim kodumuzdaki mimarinin BİREBİR aynısı
class BoneModel(nn.Module):
    def __init__(self):
        super().__init__()
        # weights=None yapıyoruz çünkü kendi eğittiğimiz ağırlıkları yükleyeceğiz
        self.net = models.densenet121(weights=None)
        self.net.classifier = nn.Linear(self.net.classifier.in_features, 1)
        
    def forward(self, x): 
        return self.net(x)

model = BoneModel().to(device)

# Eğittiğim Model
MODEL_YOLU = "mura_densenet_v1_final.pth" 

try:
    model.load_state_dict(torch.load(MODEL_YOLU, map_location=device))
    model.eval()
    print(">>> 🟢 Yapay Zeka Doktoru Göreve Hazır!")
except Exception as e:
    print(f"!!! MODEL YÜKLENEMEDİ: Lütfen .pth dosyasının klasörde olduğundan emin olun.\nHata: {e}")

# Grad-CAM için hedef katman (DenseNet121'in son katmanı)
target_layers = [model.net.features[-1]]
cam = GradCAM(model=model, target_layers=target_layers)

# 2. GÖRÜNTÜ ÖN İŞLEME 
def crop_bone_roi(img):
    """Siyah boşlukları ve harfleri siler, kemiğe odaklanır"""
    _, thresh = cv2.threshold(img, 15, 255, cv2.THRESH_BINARY)
    thresh = cv2.dilate(thresh, None, iterations=2)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        valid = [c for c in contours if cv2.contourArea(c) > 100]
        if valid:
            all_pts = np.vstack(valid)
            x, y, w, h = cv2.boundingRect(all_pts)
            if w > 30 and h > 30: 
                return img[y:y+h, x:x+w]
    return img

def analyze_xray(image):
    if image is None:
        return "Lütfen bir görüntü yükleyin.", None

    # Gradio görüntüyü RGB Numpy dizisi olarak verir, biz önce Gri'ye çevirip işleyeceğiz
    img_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    # 1. Aşama: Akıllı Kırpma (Eğitimdeki gibi)
    img_cropped = crop_bone_roi(img_gray)
    
    # 2. Aşama: CLAHE Kontrast Artırımı
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    img_clahe = clahe.apply(img_cropped)
    
    # 3. Aşama: Modele Hazırlık
    img_pil = Image.fromarray(img_clahe).convert('RGB')
    
    # DİKKAT: Test aşamasında RandomFlip veya ColorJitter KULLANILMAZ! Sadece boyut ve normalize.
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    input_tensor = transform(img_pil).unsqueeze(0).to(device)

    #TAHMİN VE HUMAN-IN-THE-LOOP KISMI
    with torch.no_grad():
        output = model(input_tensor)
        probability = torch.sigmoid(output).item()
    
    # Karar Eşikleri
    hitl_alt_sinir = 0.30
    hitl_ust_sinir = 0.70
    
    if probability >= hitl_ust_sinir:
        diagnosis = (f"🔴 OTONOM KARAR: YÜKSEK RİSK\n"
                     f"Kırık İhtimali: %{probability*100:.1f}\n"
                     f"Sistem bariz bir anomali/kırık tespit etti.")
    elif probability <= hitl_alt_sinir:
        diagnosis = (f"🟢 OTONOM KARAR: NORMAL\n"
                     f"Sağlam İhtimali: %{(1-probability)*100:.1f}\n"
                     f"Sistem kemiği temiz buldu.")
    else:
        diagnosis = (f"🟡 HUMAN-IN-THE-LOOP (DÖNGÜDEKİ İNSAN) UYARISI\n"
                     f"Model Kararsız Kaldı! (Kırık Şüphesi: %{probability*100:.1f})\n"
                     f"Lütfen yandaki XAI (Isı Haritası) görüntüsünü inceleyerek DOKTOR OLARAK SİZ KARAR VERİN.")

    # GRAD-CAM)
    targets = [ClassifierOutputTarget(0)] 
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
    grayscale_cam = grayscale_cam[0, :]
    
    # Isı haritasını, kırptığımız ve kontrastını artırdığımız resmin üzerine bindiriyoruz
    img_resized = cv2.resize(np.array(img_pil), (224, 224))
    img_float = np.float32(img_resized) / 255
    cam_image = show_cam_on_image(img_float, grayscale_cam, use_rgb=True)

    return diagnosis, cam_image

#GRADIO ARAYÜZÜ
iface = gr.Interface(
    fn=analyze_xray,
    inputs=gr.Image(type="numpy", label="Röntgen (X-Ray) Görüntüsünü Yükleyin"),
    outputs=[
        gr.Textbox(label="Klinik Karar Destek Sistemi (CDSS) Raporu", lines=4),
        gr.Image(type="numpy", label="Açıklanabilir YZ (Grad-CAM) Odak Haritası")
    ],
    title="🦴 AI Ortopedi Asistanı & Human-in-the-Loop Mimarisi",
    description="DenseNet121 modeli ile MURA veri setinde eğitilmiştir. Sistem %30 - %70 olasılık aralığında kararsız kaldığında otonom kararı durdurur ve inisiyatifi uzmana (Radyolog) bırakır. Kırmızı alanlar modelin şüphelendiği bölgeleri gösterir.",
    submit_btn="Analiz Et", 
    clear_btn="Temizle" 
)

if __name__ == "__main__":
    iface.launch()