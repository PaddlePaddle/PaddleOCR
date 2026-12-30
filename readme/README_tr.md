<div align="center">
  <p>
      <img width="800" src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/main/images/paddleocr/README/Banner.png" alt="Yıldız geçmişi">
  </p>



<h3>Dünyanın önde gelen OCR araç seti ve Belge Yapay Zekâ Motoru</h3>

[English](../README.md) | [简体中文](./README_cn.md) | [繁體中文](./README_tcn.md) | [日本語](./README_ja.md) | [한국어](./README_ko.md) | [Français](./README_fr.md) | [Русский](./README_ru.md) | [Español](./README_es.md) | [العربية](./README_ar.md) | Türkçe

<!-- icon -->

[![PyPI Downloads](https://static.pepy.tech/badge/paddleocr)](https://pepy.tech/projects/paddleocr)
[![Used by](https://img.shields.io/badge/Used%20by-6k%2B%20repositories-blue)](https://github.com/PaddlePaddle/PaddleOCR/network/dependents)
![python](https://img.shields.io/badge/python-3.9~3.13-aff.svg)
![os](https://img.shields.io/badge/os-linux%2C%20win%2C%20mac-pink.svg)
![hardware](https://img.shields.io/badge/hardware-cpu%2C%20gpu%2C%20xpu%2C%20npu-yellow.svg)

[![AI Studio](https://img.shields.io/badge/PaddleOCR-_Offiical_Website-1927BA?logo=data:image/png;base64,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&labelColor=white)](https://www.paddleocr.com)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/PaddlePaddle/PaddleOCR)
[![License](https://img.shields.io/badge/license-Apache_2.0-green)](../LICENSE)
</div>




**PaddleOCR, PDF belgelerini ve görüntüleri sektör lideri doğrulukla yapılandırılmış, LLM'e hazır verilere (JSON/Markdown) dönüştürür. 70k+ Star ile Dify, RAGFlow ve Cherry Studio gibi üst düzey projelerin güvendiği PaddleOCR, akıllı RAG ve Agentic uygulamalar geliştirmenin temelidir.**


## 🚀 Temel Özellikler

### 📄 Akıllı Belge Ayrıştırma (LLM'e Hazır)
> *LLM çağı için dağınık görselleri yapılandırılmış verilere dönüştürmek.*

* **Belge VLM**: **PaddleOCR-VL-1.8 (0.9B)**, PP-DocLayoutV4 yerleşim analizini bölge düzeyinde tanıma ve çok sayfalı son işleme ile birleştirir. PDF'leri ve görüntüleri yapılandırılmış **Markdown** veya **JSON** biçimine dönüştürür.
* **Yapıya Duyarlı Dönüştürme**: **PP-StructureV3** ile güçlendirilen bu özellik, karmaşık PDF'leri ve görüntüleri sorunsuz biçimde **Markdown** veya **JSON**'a dönüştürür. PaddleOCR-VL serisi modellerden farklı olarak tablo hücre koordinatları, metin koordinatları ve daha fazlası dahil daha ayrıntılı koordinat bilgisi sağlar.
* **Üretime Hazır Verimlilik**: Ultra küçük ayak iziyle ticari düzeyde doğruluk elde edin. Kaynakları verimli kullanarak uç/bulut dağıtımına uygun kalırken, kamuya açık benchmark'larda çok sayıda kapalı kaynak çözümü geride bırakır.

### 🔍 Evrensel Metin Tanıma (Sahne OCR)
> *Yüksek hızlı, çok dilli metin tespiti için küresel altın standart.*

* **100+ Dil Desteği**: Geniş bir küresel dil kitaplığı için yerel tanıma. **PP-OCRv6**, tek bir birleşik modelle 50 dili destekler (Çince, İngilizce, Japonca ve 46 Latin alfabeli dil) — çok dilli belgeler için model değiştirmeye gerek yoktur.
* **Karmaşık Öğe Hakimiyeti**: Standart metin tanımanın ötesinde; kimlikler, sokak görünümleri, kitaplar ve endüstriyel bileşenler dahil geniş bir ortam yelpazesinde **doğal sahne metin tespitini** destekliyoruz
* **Performans Sıçraması**: PP-OCRv6, **+4.6% tespit** ve **+5.1% tanıma** doğruluğu elde eder; bu, PP-OCRv5'in üzerindedir ve ana akım Görüntü-Dil Modellerini geride bırakır. Uçtan uca 5.2× CPU çıkarım hızlanması.

<div align="center">
  <p>
      <img width="100%" src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/main/images/paddleocr/README/Arch.jpg" alt="PaddleOCR Mimarisi">
  </p>
</div>

### 🛠️ Geliştirici Odaklı Ekosistem
* **Sorunsuz Entegrasyon**: Yapay zekâ Agent ekosistemi için önde gelen tercih—**Dify, RAGFlow, Pathway ve Cherry Studio** ile derinlemesine entegredir.
* **LLM Veri Çarkı**: Yüksek kaliteli veri kümeleri oluşturmak için eksiksiz bir pipeline; Büyük Dil Modellerinin ince ayarı için sürdürülebilir bir "Veri Motoru" sağlar.
* **Tek Tıkla Dağıtım**: Çeşitli donanım arka uçlarını destekler (NVIDIA GPU, Intel CPU, Kunlunxin XPU ve çeşitli yapay zekâ hızlandırıcıları).


## 📣 Son güncellemeler

### 2026.12.03: PaddleOCR-VL-1.8 artık kullanılabilir

- **Temel benchmark'larda ve uzun kuyruk tanımada yeni rekorlar.** VL-1.8, 97.44% puan alır (OmniDocBench v1.6), hem Real5-OmniDocBench hem de Wild-OmniDocBench'te birinci sıradadır ve MDPBench'te 90%'ı aşan ilk modeldir; puanı 91.02%'dir. Nadir karakter tanıma doğruluğu 47.92%'den 98.91%'e yükselir.
- **Ek model çıkarımı olmadan yerleşim analizi ve düzeltme.** Yeni PP-DocLayoutV4, dörtgen kutuları doğrudan tahmin eder ve okuma sırasını iyileştirir. Aynı ileri geçiş, otomatik düzeltme için sayfa deformasyonunu da kestirir.
- **Sekiz azınlık yazısı için ilk destek.** VL-1.8; Tibetçe, Uygurca, Kazakça, Moğolca, Zhuangca, Baice, Yice ve Koreceyi kapsar, CMLOCRBench'te ortalama 86.8% alır ve ikinciyi 16.5 yüzde puan geride bırakır. Hem geleneksel Moğolca hem de Liangshan Standart Yi için yerel destek sunan dünyanın ilk belge ayrıştırıcısıdır.

[Teknik rapor](https://arxiv.org/abs/2612.04209) · [Hugging Face model kartı](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) · [Kullanım kılavuzu](../docs/version3.x/algorithm/PaddleOCR-VL/PaddleOCR-VL-1.8.en.md)

<details>
<summary><strong>🔥 2026.07.22: HPD-Parsing artık kullanılabilir</strong></summary>

- **HPD-Parsing**, yüksek verimli belge ayrıştırma için tasarlanmış hafif bir görüntü-dil modelidir. Hiyerarşik paralel kod çözme paradigması ve Progressive Multi-Token Prediction (P-MTP) kullanır; rekabetçi ayrıştırma doğruluğunu korurken kamuya açık benchmark'larda 4,752 tokens/s tepe verime ulaşır.
- HPD-Parsing, özelleştirilmiş bir vLLM çalışma zamanı üzerinden hem OpenAI uyumlu sunumu hem de yerel çıkarımı destekler; bu da onu çıkarım verimliliği ve dağıtım verimi açısından yüksek talepli belge ayrıştırma senaryoları için uygun kılar.
- Ortam kurulumu, sunum ve yerel çıkarım yönergeleri için [HPD-Parsing kullanım eğitimine](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/HPD-Parsing.html) bakın.

</details>

<details>
<summary><strong>2026.06.11: PaddleOCR 3.7.0 sürümü</strong></summary>

- PP-OCRv6 öne çıkanları:

    - **Doğruluk artışı**: Medium katmanı +4.6% tespit ve +5.1% tanıma elde eder; bu, PP-OCRv5_server'ın üzerindedir ve ana akım VLM'leri (Qwen3-VL-235B, GPT-5.5) yalnızca 34.5M parametreyle geride bırakır.
    - **50 dil bir arada**: Tek model Çince, İngilizce, Japonca ve 46 Latin alfabeli dili kapsar — model değiştirmeye gerek yoktur.
    - **Özelleşmiş senaryolar**: Dijital ekranlar, nokta vuruşlu karakterler, lastik izleri ve endüstriyel metin tanımada önemli iyileştirmeler.
    - **Daha hızlı çıkarım**: 5.2× CPU hızlanması (OpenVINO), 6.1× (Apple M4, tiny), 0.13s (A100 GPU).
    - **Tüm senaryolar için üç katman**: uç, mobil ve sunucu dağıtımı için tiny (1.5M) / small (7.7M) / medium (34.5M).
    - **Model erişilebilirliği**: Tüm modeller [HuggingFace](https://huggingface.co/collections/PaddlePaddle/pp-ocrv6) ve [ModelScope](https://www.modelscope.cn/collections/PaddlePaddle/PP-OCRv6) üzerinde mevcuttur.

</details>

<details>
<summary><strong>2026.05.28: PaddleOCR 3.6.0 sürümü</strong></summary>

- PaddleOCR-VL-1.6 öne çıkanları:

    - **Yeni SOTA Doğruluk**: 96.3% üzerinde sonuç alır (OmniDocBench v1.6); OmniDocBench v1.5 ve Real5-OmniDocBench'te de yeni SOTA belirler; metin, formül ve tablo tanımada hem açık kaynak hem de tescilli çözümlerin önündedir.
    - **Kapsamlı Yetenek Yükseltmesi**: Tablo, eski belge ve nadir karakter tanımada önemli iyileştirmeler; birden fazla senaryoda mühür tanıma, spotting ve grafik anlamada belirgin güçlenme.
    - **Sorunsuz Geçiş**: Model mimarisi PaddleOCR-VL-1.5 ile tamamen aynıdır; sıfır maliyetli uyarlama sağlar—değiştirin ve kullanın.
    - **Hemen deneyin**: [HuggingFace](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) veya [Resmî Web Sitemiz](https://www.paddleocr.com) üzerinden kullanılabilir.

</details>

<details>
<summary><strong>2026.04.21: PaddleOCR 3.5.0 sürümü</strong></summary>

* **Esnek çıkarım arka uçları**: Paddle statik grafiği, Paddle dinamik grafiği veya Transformers arasında sorunsuz geçiş yapın. PaddleOCR artık Hugging Face ekosistemiyle derinlemesine entegredir ve 20 ana model, çıkarım arka ucu olarak Transformers'ı destekler.
* **Ofis belgelerinden Markdown'a**: Word, Excel ve PowerPoint gibi yaygın belge biçimlerini Markdown'a dönüştürün.
* **Ayrıştırılmış sonuçlar için DOCX dışa aktarma**: `PaddleOCR-VL` serisi, `PP-StructureV3` ve `PP-DocTranslation` artık ayrıştırılmış sonuçları Microsoft Word'de rahatça görüntülemek ve düzenlemek için DOCX olarak dışa aktarmayı destekler.
* **Resmî tarayıcı çıkarım SDK'sı**: `PP-OCRv5`'i doğrudan tarayıcıda çalıştırmayı destekleyen resmî tarayıcı çıkarım SDK'sı `PaddleOCR.js` yayımlandı.

</details>

<details>
<summary><strong>2026.01.29: PaddleOCR 3.4.0 sürümü</strong></summary>

* PaddleOCR-VL-1.5 (SOTA 0.9B VLM): Belge ayrıştırma için en yeni amiral gemisi modelimiz artık yayında!
    * **OmniDocBench'te 94.5% Doğruluk**: Üst düzey genel büyük modelleri ve özelleşmiş belge ayrıştırıcıları geride bırakır.
    * **Gerçek Dünya Dayanıklılığı**: Düzensiz şekil konumlandırma için **PP-DocLayoutV3** algoritmasını ilk kez sunar; 5 zorlu senaryoda ustalaşır: *Eğiklik, Bükülme, Tarama, Aydınlatma ve Ekran Fotoğrafı*.
    * **Yetenek Genişlemesi**: Artık **Mühür Tanıma**, **Metin Tespiti** destekler ve **111 dile** genişler (Çin'in Tibet yazısı ve Bengalce dahil).
    * **Uzun Belge Hakimiyeti**: Otomatik sayfalar arası tablo birleştirme ve hiyerarşik başlık tanımlamayı destekler.
    * **Hemen deneyin**: [HuggingFace](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5) veya [Resmî Web Sitemiz](https://www.paddleocr.com) üzerinden kullanılabilir.

</details>

<details>
<summary><strong>2025.10.16: PaddleOCR 3.3.0 sürümü</strong></summary>

- PaddleOCR-VL yayımlandı:
    - **Model Tanıtımı**:
        - **PaddleOCR-VL**, belge ayrıştırma için uyarlanmış SOTA ve kaynak açısından verimli bir modeldir. Çekirdek bileşeni PaddleOCR-VL-0.9B'dir; doğru öğe tanımayı sağlamak için NaViT tarzı dinamik çözünürlüklü görsel kodlayıcıyı ERNIE-4.5-0.3B dil modeliyle bütünleştiren, kompakt ama güçlü bir görüntü-dil modelidir (VLM). **Bu yenilikçi model 109 dili verimli biçimde destekler ve kaynak tüketimini en düşük düzeyde tutarken karmaşık öğeleri (ör. metin, tablolar, formüller ve grafikler) tanımada üstündür**. Yaygın kullanılan kamuya açık benchmark'lar ve kurum içi benchmark'lar üzerindeki kapsamlı değerlendirmelerde PaddleOCR-VL, hem sayfa düzeyinde belge ayrıştırmada hem de öğe düzeyinde tanımada SOTA performans elde eder. Mevcut çözümleri önemli ölçüde geride bırakır, üst düzey VLM'lere karşı güçlü rekabet sergiler ve hızlı çıkarım hızları sunar. Bu güçlü yönler, onu gerçek dünya senaryolarında pratik dağıtım için son derece uygun kılar. Model [HuggingFace](https://huggingface.co/PaddlePaddle/PaddleOCR-VL) üzerinde yayımlanmıştır. Herkesin indirmesi ve kullanması memnuniyetle karşılanır! Daha fazla tanıtım bilgisi [PaddleOCR-VL](https://www.paddleocr.ai/latest/version3.x/algorithm/PaddleOCR-VL/PaddleOCR-VL.html) sayfasında bulunabilir.

    - **Temel Özellikler**:
        - **Kompakt ama Güçlü VLM Mimarisi**: Kaynak açısından verimli çıkarım için özel olarak tasarlanmış, öğe tanımada olağanüstü performans elde eden yeni bir görüntü-dil modeli sunuyoruz. NaViT tarzı dinamik yüksek çözünürlüklü görsel kodlayıcıyı hafif ERNIE-4.5-0.3B dil modeliyle bütünleştirerek modelin tanıma yeteneklerini ve kod çözme verimliliğini önemli ölçüde artırıyoruz. Bu bütünleştirme, hesaplama taleplerini azaltırken yüksek doğruluğu korur; bu da onu verimli ve pratik belge işleme uygulamaları için uygun kılar.
        - **Belge Ayrıştırmada SOTA Performans**: PaddleOCR-VL, hem sayfa düzeyinde belge ayrıştırmada hem de öğe düzeyinde tanımada son teknoloji performans elde eder. Mevcut pipeline tabanlı çözümleri önemli ölçüde geride bırakır ve belge ayrıştırmada önde gelen görüntü-dil modellerine (VLM'ler) karşı güçlü rekabet sergiler. Ayrıca metin, tablolar, formüller ve grafikler gibi karmaşık belge öğelerini tanımada üstündür; bu da onu el yazısı metin ve tarihî belgeler dahil geniş bir zorlu içerik türü yelpazesi için uygun kılar. Bu, onu son derece çok yönlü kılar ve geniş bir belge türü ve senaryo yelpazesine uygun hale getirir.
        - **Çok Dilli Destek**: PaddleOCR-VL, Çince, İngilizce, Japonca, Latince ve Korece dahil ancak bunlarla sınırlı olmamak üzere başlıca küresel dilleri; ayrıca Rusça (Kiril yazısı), Arapça, Hintçe (Devanagari yazısı) ve Tayca gibi farklı yazı ve yapılara sahip dilleri kapsayan 109 dili destekler. Bu geniş dil kapsamı, sistemimizin çok dilli ve küreselleşmiş belge işleme senaryolarına uygulanabilirliğini önemli ölçüde artırır.

- PP-OCRv5 Çok Dilli Tanıma Modeli yayımlandı:
    - Latin yazısı tanımanın doğruluğu ve kapsamı iyileştirildi; Kiril, Arap, Devanagari, Telugu, Tamil ve diğer dil sistemleri için destek eklendi; 109 dilin tanınması kapsandı. Model yalnızca 2M parametreye sahiptir ve bazı modellerin doğruluğu önceki nesle göre 40%'ın üzerinde artmıştır.

</details>


<details>
<summary><strong>2025.08.21: PaddleOCR 3.2.0 sürümü</strong></summary>

- **Önemli Model Eklemeleri:**
    - İngilizce, Tayca ve Yunanca için PP-OCRv5 tanıma modellerinin eğitimi, çıkarımı ve dağıtımı sunuldu. **PP-OCRv5 İngilizce modeli, İngilizce senaryolarda 11% iyileşme sağlar; bu sonuç ana PP-OCRv5 modeline göredir. Tayca ve Yunanca tanıma modelleri sırasıyla 82.68% ve 89.28% doğruluk elde eder.**

- **Dağıtım Yeteneği Yükseltmeleri:**
    - **PaddlePaddle framework 3.1.0 ve 3.1.1 sürümleri için tam destek.**
    - **PP-OCRv5 C++ yerel dağıtım çözümünün kapsamlı yükseltmesi; artık hem Linux hem de Windows'u destekler, özellik eşdeğerliği ve Python uygulamasıyla aynı doğruluk sunar.**
    - **Yüksek performanslı çıkarım artık CUDA 12'yi destekler ve çıkarım Paddle Inference veya ONNX Runtime arka uçlarından herhangi biriyle yapılabilir.**
    - **Yüksek kararlılıklı hizmet odaklı dağıtım çözümü artık tamamen açık kaynaklıdır; kullanıcıların Docker imajlarını ve SDK'ları gerektiği gibi özelleştirmesine olanak tanır.**
    - Yüksek kararlılıklı hizmet odaklı dağıtım çözümü, elle oluşturulan HTTP istekleriyle çağrıyı da destekler; böylece istemci tarafı kod herhangi bir programlama dilinde geliştirilebilir.

- **Benchmark Desteği:**
    - **Tüm üretim hatları artık ayrıntılı benchmark'ı destekler; uçtan uca çıkarım süresinin yanı sıra katman ve modül başına gecikme verilerinin ölçülmesini sağlayarak performans analizine yardımcı olur. Benchmark özelliğinin nasıl kurulacağı ve kullanılacağı [burada](../docs/version3.x/pipeline_usage/instructions/benchmark.en.md) açıklanmıştır.**
    - **Belgeler, çıkarım gecikmesi ve bellek kullanımı gibi ana akım donanımlardaki yaygın yapılandırmalar için temel metrikleri içerecek şekilde güncellenmiştir; kullanıcılara dağıtım referansı sağlar.**

- **Hata Düzeltmeleri:**
    - Model eğitimi sırasında günlük kaydının başarısız olması sorunu giderildi.
    - Formül modelleri için veri artırma bileşeni, albumentations bağımlılığının daha yeni sürümleriyle uyumluluk için yükseltildi ve çok süreçli senaryolarda tokenizers paketini kullanırken oluşan kilitlenme uyarıları düzeltildi.
    - PP-StructureV3 yapılandırma dosyalarındaki anahtar davranışlarının (ör. `use_chart_parsing`) diğer pipeline'larla tutarsızlıkları düzeltildi.

- **Diğer İyileştirmeler:**
    - **Çekirdek ve isteğe bağlı bağımlılıklar ayrıldı. Temel metin tanıma için yalnızca asgari çekirdek bağımlılıklar gerekir; belge ayrıştırma ve bilgi çıkarma için ek bağımlılıklar gerektiğinde kurulabilir.**
    - **Windows'ta NVIDIA RTX 50 serisi grafik kartları için destek etkinleştirildi; kullanıcılar ilgili PaddlePaddle framework sürümleri için [kurulum kılavuzuna](../docs/version3.x/installation.en.md) bakabilir.**
    - **PP-OCR serisi modeller artık tek karakter koordinatlarını döndürmeyi destekler.**
    - AIStudio, ModelScope ve diğer model indirme kaynakları eklendi; kullanıcıların model indirmeleri için kaynağı belirtmesine olanak tanır.
    - PP-Chart2Table modülü aracılığıyla grafikten tabloya dönüştürme desteği eklendi.
    - Kullanılabilirliği artırmak için belge açıklamaları iyileştirildi.
</details>


[Geçmiş Kayıtları](https://paddlepaddle.github.io/PaddleOCR/latest/en/update/update.html)


## 🚀 Hızlı Başlangıç

### Adım 1: Çevrimiçi Deneyin
PaddleOCR resmî web sitesi etkileşimli **Deneyim Merkezi** ve **API'ler** sunar—kurulum gerekmez, tek tıkla deneyimleyin.

👉 [Resmî Web Sitesini Ziyaret Edin](https://www.paddleocr.com)

### Adım 2: Yerel Dağıtım
Yerel kullanım için ihtiyaçlarınıza göre aşağıdaki belgelere bakın:

- **PP-OCR Serisi**: [PP-OCR Belgeleri](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/OCR.html) sayfasına bakın
- **PaddleOCR-VL Serisi**: [PaddleOCR-VL Belgeleri](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/PaddleOCR-VL.html) sayfasına bakın
- **PP-StructureV3**: [PP-StructureV3 Belgeleri](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/PP-StructureV3.html) sayfasına bakın
- **Daha Fazla Yetenek**: [Daha Fazla Yetenek Belgeleri](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/pipeline_overview.html) sayfasına bakın


## 🧩 Daha Fazla Özellik

- Modelleri ONNX biçimine dönüştürün: [ONNX Modellerini Edinme](https://paddlepaddle.github.io/PaddleOCR/latest/en/version3.x/inference_deployment/others/obtaining_onnx_models.html).
- OpenVINO, ONNX Runtime, TensorRT gibi motorlarla çıkarımı hızlandırın veya ONNX biçimindeki modellerle çıkarım yapın: [Yüksek Performanslı Çıkarım](https://paddlepaddle.github.io/PaddleOCR/latest/en/version3.x/inference_deployment/local_inference/high_performance_inference.html).
- Çoklu GPU ve çoklu süreç kullanarak çıkarımı hızlandırın: [Pipeline'lar için Paralel Çıkarım](https://paddlepaddle.github.io/PaddleOCR/latest/en/version3.x/pipeline_usage/instructions/parallel_inference.html).
- PaddleOCR'ı C++, C#, Java vb. dillerde yazılmış uygulamalara entegre edin: [Servis Olarak Sunma](https://paddlepaddle.github.io/PaddleOCR/latest/en/version3.x/inference_deployment/serving/serving.html).

## 🔄 Çalıştırma Sonuçlarına Hızlı Bakış

### PP-OCRv5

<div align="center">
  <p>
       <img width="100%" src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/main/images/paddleocr/README/PP-OCRv5_demo.gif" alt="PP-OCRv5 Demosu">
  </p>
</div>



### PP-StructureV3

<div align="center">
  <p>
      <img width="100%" src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/main/images/paddleocr/README/PP-StructureV3_demo.gif" alt="PP-StructureV3 Demosu">
  </p>
</div>

### PaddleOCR-VL

<div align="center">
  <p>
      <img width="100%" src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/main/images/paddleocr/README/PaddleOCR-VL_demo.gif" alt="PP-StructureV3 Demosu">
  </p>
</div>


## ✨ Takipte Kalın

⭐ **Güçlü OCR ve belge ayrıştırma yetenekleri dahil heyecan verici güncellemeleri ve yeni sürümleri kaçırmamak için bu depoya Star verin!** ⭐

<div align="center">
  <p>
       <img width="1200" src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/main/images/paddleocr/README/star_paddleocr2.en.gif" alt="Yıldız Projesi">
  </p>
</div>


## 👩‍👩‍👧‍👦 Topluluk

<div align="center">

| PaddlePaddle WeChat resmi hesabı |  Teknik tartışma grubuna katılın |
| :---: | :---: |
| <img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/refs/heads/main/images/paddleocr/README/qrcode_for_paddlepaddle_official_account.jpg" width="150"> | <img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/refs/heads/main/images/paddleocr/README/qr_code_for_the_questionnaire.jpg" width="150"> |
</div>


## 😃 PaddleOCR'dan Yararlanan Öne Çıkan Projeler
PaddleOCR, inanılmaz topluluğu olmasaydı bugün bulunduğu yerde olmazdı! 💗 Uzun süredir birlikte çalıştığımız tüm ortaklarımıza, yeni iş birlikçilerimize ve adını andığımız ya da anmadığımız, tutkusunu PaddleOCR'a katan herkese kocaman teşekkürler. Desteğiniz ateşimizi körüklüyor!

<div align="center">

| Proje Adı | Açıklama |
| ------------ | ----------- |
| [Dify](https://github.com/langgenius/dify) <a href="https://github.com/langgenius/dify"><img src="https://img.shields.io/github/stars/langgenius/dify"></a>|Agentic iş akışı geliştirme için üretime hazır platform.|
| [RAGFlow](https://github.com/infiniflow/ragflow) <a href="https://github.com/infiniflow/ragflow"><img src="https://img.shields.io/github/stars/infiniflow/ragflow"></a>|Derin belge anlayışına dayalı RAG motoru.|
| [pathway](https://github.com/pathwaycom/pathway) <a href="https://github.com/pathwaycom/pathway"><img src="https://img.shields.io/github/stars/pathwaycom/pathway"></a>|Akış işleme, gerçek zamanlı analitik, LLM pipeline'ları ve RAG için Python ETL framework'ü.|
| [MinerU](https://github.com/opendatalab/MinerU) <a href="https://github.com/opendatalab/MinerU"><img src="https://img.shields.io/github/stars/opendatalab/MinerU"></a>|Çok türlü Belgeden Markdown'a Dönüştürme Aracı|
| [Umi-OCR](https://github.com/hiroi-sora/Umi-OCR) <a href="https://github.com/hiroi-sora/Umi-OCR"><img src="https://img.shields.io/github/stars/hiroi-sora/Umi-OCR"></a>|Ücretsiz, Açık Kaynak, Toplu Çevrimdışı OCR Yazılımı.|
| [cherry-studio](https://github.com/CherryHQ/cherry-studio) <a href="https://github.com/CherryHQ/cherry-studio"><img src="https://img.shields.io/github/stars/CherryHQ/cherry-studio"></a>|Birden fazla LLM sağlayıcısını destekleyen bir masaüstü istemcisi.|
| [haystack](https://github.com/deepset-ai/haystack)<a href="https://github.com/deepset-ai/haystack"><img src="https://img.shields.io/github/stars/deepset-ai/haystack"></a> |Özelleştirilebilir, üretime hazır LLM uygulamaları oluşturmak için yapay zekâ orkestrasyon framework'ü.|
| [OmniParser](https://github.com/microsoft/OmniParser)<a href="https://github.com/microsoft/OmniParser"><img src="https://img.shields.io/github/stars/microsoft/OmniParser"></a> |OmniParser: Saf Görüntü Tabanlı GUI Agent için Ekran Ayrıştırma aracı.|
| [QAnything](https://github.com/netease-youdao/QAnything)<a href="https://github.com/netease-youdao/QAnything"><img src="https://img.shields.io/github/stars/netease-youdao/QAnything"></a> |Herhangi Bir Şeye Dayalı Soru ve Yanıt.|
| [Daha fazla proje](../awesome_projects.md) | [PaddleOCR tabanlı daha fazla proje](../awesome_projects.md)|
</div>

## 👩‍👩‍👧‍👦 Katkıda Bulunanlar

<div align="center">
<a href="https://github.com/PaddlePaddle/PaddleOCR/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=PaddlePaddle/PaddleOCR&max=400&columns=20"  width="800"/>
</a>
</div>

## 🌟 Star

<div align="center">
  <p>
      <img width="800" src="https://api.star-history.com/svg?repos=PaddlePaddle/PaddleOCR&type=Date" alt="Yıldız geçmişi">
  </p>
</div>


## 📄 Lisans
Bu proje [Apache 2.0 lisansı](../LICENSE) ile yayımlanmıştır.

## 🎓 Atıf

PaddleOCR araştırmanıza yardımcı oluyorsa lütfen **PaddleOCR 3.0** ve **PaddleOCR-VL** çalışmalarını alıntılayın. Daha fazla makale, araştırma özeti ve BibTeX kaydı için [PaddleOCR Araştırma Makaleleri](../docs/papers.en.md) sayfasına bakın.

```bibtex
@misc{cui2025paddleocr30technicalreport,
      title={PaddleOCR 3.0 Technical Report},
      author={Cheng Cui and Ting Sun and Manhui Lin and Tingquan Gao and Yubo Zhang and Jiaxuan Liu and Xueqing Wang and Zelun Zhang and Changda Zhou and Hongen Liu and Yue Zhang and Wenyu Lv and Kui Huang and Yichao Zhang and Jing Zhang and Jun Zhang and Yi Liu and Dianhai Yu and Yanjun Ma},
      year={2025},
      eprint={2507.05595},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2507.05595},
}

@misc{cui2025paddleocrvlboostingmultilingualdocument,
      title={PaddleOCR-VL: Boosting Multilingual Document Parsing via a 0.9B Ultra-Compact Vision-Language Model},
      author={Cheng Cui and Ting Sun and Suyin Liang and Tingquan Gao and Zelun Zhang and Jiaxuan Liu and Xueqing Wang and Changda Zhou and Hongen Liu and Manhui Lin and Yue Zhang and Yubo Zhang and Handong Zheng and Jing Zhang and Jun Zhang and Yi Liu and Dianhai Yu and Yanjun Ma},
      year={2025},
      eprint={2510.14528},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2510.14528},
}
```
