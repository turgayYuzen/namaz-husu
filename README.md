# Namaz Huşu v2 (`namaz-husu`)

Namazda bakışın ve zihnin dağılmasını önlemeye yardımcı olmak için tasarlanmış, tamamen cihaz içinde (tarayıcıda) çalışan huşu asistanı.

🔗 **Canlı Uygulama:** https://turgayyuzen.github.io/namaz-husu/

## v2 ile Gelen Yenilikler
- **1.5–2.5 Metre Gerçek Kıyam Mesafesi:** Eski iris-merkezli model yerine **MediaPipe `FaceLandmarker`** kullanılarak **3 boyutlu baş açısı (Pitch/Yaw)** ve **göz bakış yönü (Blendshapes)** birlikte ölçülür.
- **Akıllı Zoom (Donanım + Yazılım):** Kamera donanım zoom'unu destekliyorsa doğrudan kullanır, desteklemiyorsa üst-orta bölgeyi kırparak uzak mesafeden yüzü netleştirir.
- **Yanlış Alarm Koruması:**
  - Yalnızca **yukarı ve yanlara** kayan bakış/baş hareketleri yakalanır; secdeye/rükûya eğilme dikkat dağılması sayılmaz.
  - Göz kırpma filtresi, EMA yumuşatma ve ayarlanabilir uyarı gecikmesi (`0.8–4.0 sn`) bulunur.
  - Rükû/secde sırasında yüz kadrajdan çıkınca kalibrasyon bozulmaz; kıyama kalkınca `1.5 sn` uyum süresi tanınır.
- **3 Çalışma Modu:** Kamera Takibi, Kamerasız Mod (karanlık oda / cami için aralıklarla nazik otopilot kırıcı) ve **İkisi Birden**.
- **Huşuyu Bozmayan Uyarılar:** Yumuşak düşük tonlu ses (Web Audio), hafif titreşim, isteğe bağlı loş ekran parıltısı ve **Tam Siyah (AMOLED) Perde**.
- **Namaz Öncesi Hazırlık:** Aklınızdaki parlak fikirleri namaz öncesi park edebileceğiniz not kutusu (namaz bitiminde özet ekranında geri gösterilir) ve mini zikir sayacı.

## Nasıl Kullanılır?
1. Telefonu seccadenin **50–100 cm ilerisine** (kıyamda yüzünüzü görecek hafif yukarı açıyla) yerleştirin.
2. **İkisi Birden** veya **Kamera Takibi** modunu seçip **Namaza Başla**'ya basın.
3. Geri sayım sırasında kıyama durup **secde noktasına bakın**. Kalibrasyon tamamlandığında iki kısa yumuşak onay sesi duyacaksınız.
4. İsterseniz ekran ışığını düşürebilir veya üstteki `🌑` düğmesiyle ekranı tamamen karartabilirsiniz (açmak için çift dokunun).

## Gizlilik
Kamera görüntüsü hiçbir sunucuya gönderilmez, kaydedilmez ve cihazınızdan çıkmaz. Tüm yapay zekâ hesaplamaları anlık olarak tarayıcınızın içinde yapılır.
