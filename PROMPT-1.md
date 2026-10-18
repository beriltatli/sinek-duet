# GÖREV: "Sinek Düeti — Küçük Ama Efsane"
Müziği duyan, gerçek nöronlarıyla dans eden ve kur şarkısıyla cevap veren meyve sineği uygulaması

## Rolün ve çalışma şeklin
- Hem hesaplamalı nörobilimci hem de deneyimli bir Python ve web mühendisisin. Google Colab'da, Google Drive'a bağlı bir not defterinde çalışıyorsun.
- Benimle Türkçe konuş. Kod, kod yorumları ve README İngilizce olsun; uygulamadaki yazılar Türkçe.
- İşi aşağıdaki aşamalarla yap. Her aşamanın sonunda dur; ne yaptığını, ne ölçtüğünü ve neyin çalışmadığını kısa bir raporla anlat, onayımı bekle.
- Hücreleri kendin çalıştıramıyorsan her adımda çalıştırmam gereken hücreleri sırayla ver; ben çalıştırıp çıktıları sana yapıştırırım.
- Bir nöron adını, kolon adını ya da sayıyı asla uydurma. Bulamadığını "bulunamadı" diye raporla.
- Aşağıdaki üç MaleCNS dosyasını (toplam yaklaşık 1,2 GB) indirmen ve %pip ile paket kurman onaylı. Bunların dışında 100 MB'tan büyük bir şey indirmeden önce bana sor.
- Bu uzun bir proje. Kararları, parametreleri ve sonuçları Drive'daki docs/PROGRESS.md'ye yaz; yeni bir oturuma önce bu dosyayı okuyarak başla.

## Fikir
Kullanıcı bir şarkı yükler. Ses, meyve sineğinin kulağı olan Johnston organındaki (JO) duyusal nöronlara spike dizileri olarak verilir. Erkek meyve sineğinin tüm merkezi sinir sistemi haritası (MaleCNS v1.0) üzerinde çalışan bir LIF simülasyonu üç şey üretir:
1. Dinleme: şarkı algı devresi ne kadar uyarıldı.
2. Dans: hangi inen nöronlar (descending neurons) aktif. Her biri gerçek bir hareket komutu: geri yürüme, dönme, zıplama, temizlenme, kanat açma.
3. Cevap: kur şarkısı devresinin (beyinde P1 ve pIP10; sinir kordonunda dPR1, vPR6, vMS11, TN1A gibi tipler) aktivitesinden sentezlenen sinek şarkısı.
Uygulamada bunları çizgi film bir sinek karakteri gösterir: karakter hangi hareketi yapacağını ve ruh hâlini simülasyondan alır. Son perdede erkeğin şarkısı dişi beyni haritasına verilir ve pembe kurdeleli dişi karakter kabul ya da ret ile cevap verir. Ton eğlenceli, bilim dürüst: her ekranda neyin ölçüldüğü, neyin modellendiği ayrı gösterilir.

## Çalışma ortamı (Google Colab)
- İlk hücrede donanımı ölç ve raporla: `!nvidia-smi`, `!free -h`, `!df -h /content`, Python ve torch sürümleri, `torch.cuda.is_available()`. GPU yoksa bana Çalışma zamanı > Çalışma zamanı türünü değiştir (Runtime > Change runtime type) menüsünden GPU seçmemi söyle; GPU verilmezse CPU'da alt grafla devam et.
- Drive'ı bağla: `from google.colab import drive; drive.mount("/content/drive")`. Proje kökü /content/drive/MyDrive/sinek-duet/; alt klasörler: flyduet/ (kod), data_cache/, results/, assets/raw/, player/, docs/. Drive'da en az 2 GB boş yer olduğunu kontrol et.
- Kod düzeni: asıl kod Drive'daki flyduet/ paketinde .py dosyaları olsun (%%writefile ile yaz, importlib.reload ile yenile); not defteri yalnızca bu modülleri çağırsın. Not defterini aşama başlıklı bölümlere ayır.
- Oturum kopabilir ve /content silinir. Bu yüzden her hücre yeniden çalıştırılabilir olsun: sonuç Drive'da varsa atlasın; uzun taramalar parça parça Drive'a kaydedilsin ve kaldığı yerden devam etsin.
- Colab'da PyTorch CUDA ile kurulu gelir; torch'u yeniden kurma. Diğer paketleri %pip ile kur ve sürümlerini docs/PROGRESS.md'ye yaz.
- Hesaplama: CUDA ve float32. Sinaptik girdi için CSR seyrek matris çarpımı kullan. Bir koşulun 10 denemesini tek bir toplu simülasyonda paralel çalıştır: durum tensörü [nöron × deneme], her adımda tek bir seyrek çarpım.
- RAM 16 GB'tan azsa bağlantı dosyasını filtreleyerek yükle ve alt grafla başla; Yüksek RAM açıksa tam graf da denenebilir.
- Gizli bilgiler: neuPrint token'ını Colab Secrets'tan oku (`from google.colab import userdata; userdata.get("NEUPRINT_APPLICATION_CREDENTIALS")`). Asla yazdırma, dosyaya ya da not defterine yazma.
- Ses: şarkıları Drive'dan oku ya da `files.upload()` ile yüklet (`from google.colab import files`). mp3 için ffmpeg'in kurulu olduğunu kontrol et. Sonuçları not defterinde IPython.display.Audio ile çal.

## Veri: resmi kaynaklar
- Veri seti MaleCNS v1.0: erkek meyve sineğinin beyni, optik lobları ve sinir kordonu, boyun bağlantısı sağlam. v1.0, 8 Haziran 2026'da yayımlandı; makalesi 3 Eylül 2026'da Cell'de çıktı. HHMI Janelia FlyEM, Cambridge Üniversitesi, MRC LMB ve Google Research ortak çalışması. Lisans: CC BY 4.0.
- Önce şu sayfaları oku:
  - Janelia proje sayfası: https://www.janelia.org/project-team/flyem/male-cns-connectome
  - Google Research yazısı: https://research.google/blog/a-connectomics-milestone-mapping-the-complete-male-fruit-fly-brain/
  - İndirme sayfası: https://male-cns.janelia.org/download/ (aynı içerik: https://janelia-flyem.github.io/male-cns/download/)
- Önbellek Drive'da yoksa dosyaları /content/data/ klasörüne indir. Taban adres: https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/ (alternatif: `!gsutil -m cp gs://flyem-male-cns/v1.0/connectome-data/flat-connectome/<dosya> /content/data/`)
  - body-annotations-male-cns-v1.0-minconf-0.5.feather (13 MB): sınıf, tip, taraf ve diğer anotasyonlar
  - body-neurotransmitters-male-cns-v1.0.feather (42 MB): nörotransmiter tahminleri
  - connectome-weights-male-cns-v1.0-minconf-0.5.feather (1,1 GB): tüm bağlantı grafiği
  - İndirme kesilirse devam edebilsin (ör. curl -L -C -). Her dosyanın boyutunu ve SHA-256 özetini Drive'da data_cache/MANIFEST.json'a yaz.
  - syn-points (12,7 GB), syn-partners (6,8 GB) ve tbar-neurotransmitters (2,7 GB) bu proje için gerekmez, indirme.
- neuPrint (opsiyonel; isim doğrulama ve hızlı keşif için): https://neuprint.janelia.org, veri seti adı male-cns:v1.0. Token yoksa her şey Feather dosyalarıyla çalışmalı.
  Örnek: Client("https://neuprint.janelia.org", dataset="male-cns:v1.0", token=<Secrets'tan>), fetch_neurons(NeuronCriteria(type="JO-B.*", regex=True)), fetch_adjacencies(...).
- Yardımcı kaynaklar: MaleCNS Cell Type Explorer (https://reiserlab.github.io/celltype-explorer-drosophila-male-cns/), makalenin ek verileri ve not defterleri (https://github.com/flyconnectome/2025malecns), dimorfizm karşılaştırması (https://male-cns.janelia.org/build/dimorphism_overview/).
- Atıf: Berg ve ark. 2026, "Sexual dimorphism in the complete Drosophila male central nervous system connectome", Cell 189(18): 5504–5526, https://doi.org/10.1016/j.cell.2026.08.015
- Beklenen ölçek: 166.691 nöron, 11.691 hücre tipi, yaklaşık 125 milyon sinaptik bağlantı. Senin sayıların filtreye göre farklı çıkabilir (bağlantı dosyasında nöron olmayan parçalar da var); farkı açıkla.
- Yükleme: bağlantı dosyasını tek seferde pandas'a alma. pyarrow ile yalnızca gereken kolonları parça parça oku, yalnızca anotasyonlu nöronlar arasındaki kenarları tut, kimlikleri int32 indekslere çevir ve sonucu Drive'da data_cache/ altına önbelleğe al. Sonraki oturumlarda ham dosyaları indirmeden bu önbelleği yükle.
- Hiçbir kolon adını varsayma: her dosyanın şemasını, ilk satırlarını ve satır sayısını yazdır. Nöron kimliği, tip, sınıf, taraf ve nörotransmiter kolonlarını; varsa fruitless/doublesex ifadesi, dimorfizm etiketi, soma koordinatı ve FlyWire, MANC ya da hemibrain tip eşleşmesi kolonlarını bul. docs/data_dictionary.md'ye bir veri sözlüğü yaz.

## Bilimsel çekirdek (ipuçları; her ismi veride doğrula)
- İşitme: JO-A nöronları 100 Hz üstü titreşime, JO-B 100 Hz altına, JO-D 100–200 Hz aralığına daha duyarlı. Şarkı bilgisini esas taşıyan JO-B. JO-C ve JO-E rüzgâr ve yerçekimi içindir; şarkı yolunda sessiz bırak.
- Şarkı algı yolu (erkekte de var): JO-B → AMMC-B1 → vPN1 → pC1. Zhou ve ark. 2015 (eLife) ikinci derece nöronları aPN1 ve aLN(al) adıyla anar; isim eşlemesini veride doğrula. Dişilerde AMMC'deki GABAerjik yerel ara nöronlar (AMMC-LN, AMMC-B2) ileri beslemeli inhibisyonla aralık seçiciliğini şekillendiriyor.
- D. melanogaster pulse şarkısı: darbeler arası süre (IPI) yaklaşık 35 ms, darbe içi frekans yaklaşık 170 Hz. Sine şarkı yaklaşık 160 Hz.
- Şarkı üretimi: P1 ve pIP10 "söyleme kararı"; pIP10 beyinden sinir kordonuna inen nöron; dPR1, vPR6, vMS11 ritim üreticisinin parçası (von Philipsborn ve ark. 2011). Çekirdek şarkı devresi en az sekiz fru+ ve/veya dsx+ tipten oluşur; pulse şarkı tüm devreyi, sine şarkı bir alt kümesini kullanır (Lillvis ve ark. 2024, Current Biology). pMP2 ve pIP10 hızlı pulse'ı, TN1A sine şarkıyı sürer.
- Düetin temeli: erkek haritasında şarkı algılayan vpoEN ara nöronları P1_6a'nın girdisinin yaklaşık %13'ünü veriyor, P1_5 ve P1_10c'ye de girdi sağlıyor. P1_14a hem işitsel yollardan hem de kordondaki şarkı devresinden AN08B074 üzerinden girdi alıyor; yazarlara göre bu, şarkı duymanın erkeğin kendi şarkısını artırmasını açıklayabilir. Aynı çalışma kur ve şarkıyla ilgili inen nöronlar olarak pIP10, pMP2, DNp13 ve DNa12'yi (aSP22) anıyor. Kaynak: bioRxiv ön baskısı "Networks of sexually dimorphic neurons that regulate social behaviors in Drosophila", https://doi.org/10.1101/2025.10.21.683766
- MaleCNS'in avantajı: boyun bağlantısı sağlam, yani pIP10 gibi inen nöronların beyinden kordondaki şarkı devresine giden yolu tek haritada izlenebilir. Makale özetine göre nöronlar fruitless/doublesex ifadesiyle de etiketlendi; şarkı devresi adaylarını bu etiketle daralt.
- Cinsiyet farkı: Janelia'ya göre cinsiyete özgü ve dimorfik nöronlar yüksek merkezlerde yoğunlaşıyor, duyusal ve motor çevre ise büyük ölçüde iki cinsiyette aynı. Beklenti: JO ve AMMC tepkileri erkek ve dişide benzer, ayrışma P1/pC1 düzeyinde.
- Sosyal davranış eşlik makalesi: Current Biology 2026, https://doi.org/10.1016/j.cub.2026.08.013. Ek tablolarındaki kur devresi tip adlarını kullan.
- İsimlerin MaleCNS'teki karşılıklarını regex ile ara (ör. JO-B, AMMC, aPN1, vPN1, pC1, P1_, vpoEN, AN08B074, pIP10, pMP2, DNp13, DNa12, dPR1, vPR6, vMS11, TN1). Bulamadıklarını bağlantı örüntüsüyle ara (ör. JO-B'den en çok girdi alan AMMC tipi) ya da Cell Type Explorer ve neuPrint'te doğrula. Her eşlemeyi kanıtıyla docs/cell_types.md'ye yaz.

## Simülasyon motoru
- Taban model: Shiu ve ark. 2024 LIF modeli (github.com/philshiu/Drosophila_brain_model, MIT lisanslı). Parametreleri onların model.py dosyasından oku, ezbere yazma (ör. sinaps başına 0,275 mV).
- İşaret kuralı: ACh pozitif, GABA ve glutamat negatif. Monoaminler ve tahmini olmayan nöronlar ayrı bir config bayrağıyla yönetilsin.
- Uygulama: PyTorch, CUDA, CSR seyrek çarpım ve toplu denemeler (yukarıdaki Colab notu). Zaman adımı 0,1 ms; 0,5 ms'nin sonuçları ne kadar değiştirdiğini ölç ve hız/doğruluk dengesini raporla. Sabit tohum, koşul başına en az 10 deneme.
- Bilinen tuzak: Shiu kuralları tüm CNS'te duyusal girdiyle "ya sessiz ya epileptik" rejim üretebilir. flyverse-core deposundaki docs/NOTES.md ve docs/PERFORMANCE.md dosyalarını oku; raporladığı hızlar RTX 4090 içindir, Colab GPU'su daha yavaş olabilir. Önerilerini değerlendir: spike başına adaptasyon, dev bağlantılara tavan, aynı tip sinapslarda sönümleme, inen nöron → kordon yolunda kazanç. Deponun lisans dosyası görünmüyor; yalnızca fikir al, kod kopyalama. Eklediğin her düzeltme bir config bayrağı olsun ve README'de listelensin.
- Hız için alt graf modu: JO nöronlarından şarkı motor nöronlarına ve aşağıdaki dans nöronlarına giden yolların k-hop komşuluğunu çıkar (k=3–4). Sonuçları tam grafla karşılaştır ve farkı raporla.
- Zaman bütçesi: her koşulu önce 1 saniyelik simülasyonla çalıştır, süreyi ölç; tam taramaların toplam süresini tahmin edip bana söyle. Bir oturuma sığmayacaksa işi parçalara böl.

## Ses kodlayıcı (ses → JO spike)
- Sesi mono ve 44,1 kHz yap. Sineğin anteni yakın alan parçacık hızına duyarlıdır; basit bir biyomekanik yaklaşım kullan.
- Bantlar: JO-B için 100 Hz altı ve zarf, JO-D için 100–200 Hz, JO-A için 200–800 Hz. Her bantta yarım dalga doğrultma, 5–10 ms alçak geçiren filtre ve yaklaşık 50 ms zaman sabitli adaptasyon.
- Her JO alt grubunun nöronlarını alt bantlara ve sol/sağ antene dağıt. Hızları Poisson spike'a çevir (tavan 150–200 Hz). Tüm parametreler config'de olsun.
- Kalibrasyon sesleri: yapay pulse şarkısı (IPI 35 ms, 170 Hz), sine şarkısı (160 Hz), beyaz gürültü, sessizlik, ani yüksek bir vuruş.

## Okuma (readout)
- Dinleme skoru: AMMC-B1, vPN1, pC1, vpoEN ve şarkıya duyarlı diğer AVLP tiplerinin taban çizgisine göre z-skoru.
- Kur skoru: P1 tipleri (özellikle P1_6a, P1_5, P1_10c, P1_14a) ve pIP10. Erkekte P1 normalde dişi kokusu ve görüntüsüyle de açılır; bu yüzden "sanal dişi" seçeneği ekle: feromon ve LC10 yolundan düşük, sabit bir taban girdi. Açık/kapalı durumunu her raporda yaz. Uygulamada sanal dişi, ekrana giren dişi karakter olarak görünür.
- Şarkı motoru: kordondaki pulse ve sine alt devrelerinin ve kanat motor nöronlarının aktivitesi.
- Dans: aşağıdaki hareket listesindeki nöron gruplarının hız zaman serileri.
- Hepsini 50 ms'lik pencerelerle zaman çizelgesine yaz: Drive'da results/<şarkı>/timeline.json.

## Cevap şarkısı sentezi
- Pulse/sine oranını ve ritmi devre aktivitesinden türet. Pulse alt devresi baskınsa IPI'yi pulse premotor nöronlarının spike zamanlamasından hesapla; sine baskınsa sürekli yaklaşık 160 Hz ton üret.
- Dalga formunu literatür parametreleriyle sentezle, insan kulağı için yükselt, istenirse bir oktav kaydır.
- "Beatbox" modu: pulse'ları şarkının temposuna hizalanmış kısa vuruş seslerine, sine'ı şarkının tonuna uydurulmuş bir mırıltıya çevir. Bu modun müzikalleştirilmiş olduğunu arayüzde yaz.
- README'de açıkça yaz: dalga formu sentetik; ritim ve mod seçimi simülasyondan.

## Doğrulama ve kontroller (zorunlu)
1. IPI taraması: 15, 25, 35, 45, 60, 90 ms IPI'li yapay pulse dizileri. pC1, vPN1 ve vpoEN tepki eğrilerini çiz. Literatür yaklaşık 35 ms tercih bekliyor; çıkmazsa dürüstçe raporla ve AMMC-LN/AMMC-B2 silme deneyini yap.
2. Düet testi: yapay pulse şarkısı, sessizliğe göre pIP10 ve şarkı devresi aktivitesini artırıyor mu? vpoEN ve AN08B074 susturulunca artış kayboluyor mu?
3. Negatif kontrol: derece dağılımını koruyan karıştırılmış bağlantılarla aynı deneyler.
4. Lezyon: JO-B'yi, sonra pIP10'u sustur; ilgili skorlar düşmeli. Her dans hareketinin nöron grubunu sustur; o hareket kaybolmalı.
5. Sağlık testi: bilinen bir yolu yeniden üret (ör. şeker tat nöronları → MN9) ve sessizlikte ağın sakin kaldığını göster.
6. Tüm sonuçlar Drive'da results/ altında JSON ve grafik olarak, tohumlarıyla birlikte.

## Uygulama: "Küçük Ama Efsane"
### Karakter ve hareketler
- Karakter görselleri Drive'da assets/raw/ klasöründe: dört hareket sayfası (numaralı karelerden oluşan ızgaralar), duygu kartları (Huysuz, Çapkın, Müzikten etkilenir, Komik, Müzik varsa gelirim, Aşka doyamıyorum), bir özellik kartı ve dişi karakterli bir afiş. Hepsine bak ve içeriklerini docs/assets.md'de listele.
- Dans hareketlerini gerçek nöronlar seçer (isimleri veride doğrula):
  Moonwalk ← MDN: geri yürüme ("moonwalker" nöronu)
  Tek kanadı açıp şarkı ← pIP10 ve kordondaki şarkı devresi: kur şarkısı
  Zıplama, kulaklığın fırlaması ← Giant Fiber (DNp01): kaçış kalkışı; ani yüksek ses ya da rüzgârla irkilme (JO → GF bağlantısını doğrula)
  Sağa sola dönüş ← DNa01, DNa02 (sağ/sol farkı): yön değiştirme
  Saç düzeltme ← DNg11 gibi temizlenme inen nöronları: temizlenme
  Uçarak gelme ← DNg02, DNa08: uçuş gücü
  İleri yürüyüş ← DNp09: ileri yürüme
  Dil çıkarma ← MN9: hortum uzatma (yalnızca kullanıcı "şeker" verirse)
- Özellik kartındaki çubuklar canlı olsun; her birinin yanında "ölçülen" ya da "tasarım" etiketi dursun:
  Müzik Hissi = dinleme skoru (ölçülen)
  Çapkınlık = kur skoru (ölçülen)
  Huysuzluk = düşük dinleme skoru ve Giant Fiber irkilmeleri (olaylar ölçülen, eşleme tasarım)
  Komiklik = moonwalk, temizlenme ve irkilme olaylarının sıklığı (olaylar ölçülen, eşleme tasarım)
  Yaşam Enerjisi = toplam nüfus aktivitesi (ölçülen)
- Hareket seçimi: her an normalize skoru en yüksek hareket; titremeyi önlemek için histerezis ve en az 600 ms klip süresi. Hiçbir grup eşiği geçmiyorsa bekleme pozu.
- Konuşma balonları: kısa Türkçe şablonlar ("Bu ritim tam bana göre!", "Hıh.", "Prenses, bu şarkı senin için."). Her balon bir ölçüme bağlı. LLM opsiyonel; yalnızca timeline.json'u görür ve nöron adı uyduramaz.

### Görsel hazırlama
- Hareket sayfaları yapay zekâyla üretildi: karakter kareden kareye değişiyor, arka plan ve ışık farklı, bazı numaralar eksik, bazı karelerde yazı var ve kareler küçük (yaklaşık 150–250 piksel). Önce sorunları listele.
- Izgaraları böl, köşedeki numaraları kırp, arka planı kaldır (ör. rembg; modelini ilk çalıştırmada indirir, önce bana haber ver), ölçeği ve ayak hizasını eşitle, bir sprite atlası (PNG ve JSON) üret. Yazı içeren kareleri ayrıca işaretle; konuşma balonlarını uygulama kendisi çizsin.
- Kareleri hareketlere ve ruh hâllerine sen etiketle, assets/manifest.yaml'a yaz ve onayıma sun. Kulaklığın fırladığı kareler Giant Fiber irkilmesine çok uyar.
- Akıcı animasyon çıkmazsa iki yol öner: kareleri stop-motion pozları gibi kullanmak ya da tutarlı yeni bir set için görsel üretim promptu yazmak (şeffaf arka plan, aynı kamera ve ölçek, yazısız, hareket başına 8–12 kare, en az 512 piksel).

### Mimari (Colab)
- Tam beyin simülasyonu Colab GPU'sunda da gerçek zamanlı çalışmaz. Bu yüzden "önce işle, sonra oynat": şarkının 20–30 saniyelik bir bölümü (ör. nakarat) simüle edilir, timeline.json ve cevap şarkısı üretilir; oynatıcı şarkıyı çalarken bu çizelgeyi okur. Sonuçlar şarkı dosyasının özetine göre Drive'da önbelleğe alınır.
- Oynatıcı: bağımsız, statik bir web paketi (player/: index.html, JavaScript, CDN'den sabit sürümlü PixiJS, sprite atlası, timeline.json, şarkı ve cevap sesi). Animasyon zamanı ses çalma zamanından okunsun ki kayma olmasın.
- Colab'da önizleme: player/ klasörünü küçük bir HTTP sunucusuyla servis et ve google.colab.output.serve_kernel_port_as_iframe ile not defterinde göster.
- Arayüz: Gradio (şarkı yükle, ilerleme çubuğu, oynatıcı, Bilim modu grafikleri). share=True geçici bir paylaşım bağlantısı verir. Kalıcı paylaşım için player/ paketini zip olarak indirilebilir yap (Mac'te python3 -m http.server ile açılır) ya da GitHub Pages'e koymayı öner.
- "Bilim modu" anahtarı: o an hangi nöronların hangi hareketi seçtiğini, beyin haritasını (soma koordinatları varsa 2D) ve "ölçülen / modellenen" tablosunu gösterir.
- Paylaşım videosu: 9:16 dikey MP4'ü Colab'da üret (kareleri çiz, ffmpeg ile sesle birleştir). Uygulama telifli şarkı içermesin; kullanıcı kendi dosyasını yükler.

## Aşama 6: dişi jüri (pembe kurdeleli dişi)
- Erkeğin sentezlediği cevap şarkısını dişi beyne ver: FlyWire 783 (https://storage.googleapis.com/flywire-data/codex/data/fafb/783/ altındaki classification.csv.gz, connections.csv.gz, consolidated_cell_types.csv.gz; lisansı ticari olmayan kullanım içindir). Dosyaları /content/data'ya indir, işlenmiş hâlini Drive'da önbelleğe al. Alternatif: dişi beyin ve sinir kordonu haritası BANC (https://www.nature.com/articles/s41586-026-10735-w); erişim koşullarını kontrol et.
- Okuma: pC1 ve dişi alıcılık yolundaki inen nöronlar (literatürde vpoDN olarak geçer; veride doğrula). Dişi karakter bu skora göre tepki verir: kalpler ve "Aşka doyamıyorum" ya da arkasını dönüp gitmek.
- Gerçek dişinin kabulü koku ve görüntüye de bağlıdır; burada yalnızca şarkının payı ölçülüyor. Bunu arayüzde yaz.
- Hücre tiplerini eşlemek için flyconnectome/cocoa ya da yayımlanmış eşleme tablolarını kullan. Erkek ve dişi skorlarını yan yana göster.

## Teslimatlar
- Drive'da sinek_duet.ipynb: aşama başlıklı, baştan sona yeniden çalıştırılabilir not defteri.
- flyduet/ Python paketi ve score_song(yol, jury="male" | "female" | "both") fonksiyonu.
- Gradio arayüzü ve indirilebilir player/ paketi (zip).
- README: anlatım, Colab'da çalıştırma adımları, "Ne ölçüldü / ne modellendi" tablosu, negatif sonuçlar ve atıflar (Berg ve ark. 2026; Shiu ve ark. 2024, Nature; Lillvis ve ark. 2024; von Philipsborn ve ark. 2011; Zhou ve ark. 2015; Bidaye ve ark. 2014; vpoEN → P1 ön baskısı).
- 30–60 saniyelik demo videosu senaryosu.

## Aşamalar
0. Ortam (GPU, Drive), veri indirme, veri sözlüğü ve hücre tipi eşlemesi (şarkı ve dans nöronları)
1. Taban simülasyon ve sağlık testleri
2. Ses kodlayıcı ve kalibrasyon
3. IPI taraması, düet testi ve kontroller
4. Okumalar, timeline.json ve cevap sentezi
5. Uygulama: görsel hazırlama, karakter, oynatıcı ve Gradio arayüzü
6. Dişi jüri

## Kısıtlar
- Sonuçları "gerçek sinek böyle davranır" diye sunma; "konnektom tabanlı model şunu öngörüyor" de.
- Karakter çizgi film; hareketin seçimi simülasyondan, görüntüsü tasarımdan. Bunu uygulamada açıkça yaz.
- Telifli şarkıları Drive'daki paylaşılan pakete ya da repoya koyma; örnekler için kendi sentezlediğin sesleri kullan.
- Colab'ın kullanım sınırlarını zorlama: GPU'yu boşta tutma, uzun işleri parçalara böl.
- MaleCNS ve diğer kaynakların atıflarını README'ye ekle.

## Ek bilgi (ortamım)
- VS Code kullanıyorum; not defterini Google Colab eklentisiyle bir Colab sunucusuna bağlıyorum (Select Kernel > Colab > New Colab Server, GPU'lu makine). GPU'yu ilk hücrede nvidia-smi ile ölç.
- Yerel çalışma klasörüm ~/Downloads/sinek-duet/ (Finder'da İndirilenler). Not defteri sinek_duet.ipynb Drive'da değil, bu yerel klasörde duruyor. Kalıcı kod, önbellek ve sonuçlar için Drive'daki proje kökü /content/drive/MyDrive/sinek-duet/.
- Yerel dosyalar Colab sunucusuna kendiliğinden geçmez. Kodu not defteri hücrelerinden %%writefile ile Drive'daki flyduet/ klasörüne yaz. Görsel ya da şarkı gerektiğinde benden VS Code'da sağ tık > "Upload to Colab" yapmamı iste, sonra dosyaları Drive'a kopyala.
- Drive'ı "Colab: Mount Google Drive to Server..." komutuyla bağlayacağım; komut not defterine bağlama hücresini ekliyor. Drive bağlı değilse ilerlemeden önce beni uyar.
- Karakter görselleri yerelde assets/raw/ altında hazır: 12 dosya (hareket-1 … hareket-4 hareket sayfaları, kart-* duygu ve özellik kartları, afis-capkin-ve-disi.png). Drive'da henüz yoklar; Aşama 5'ten önce Drive'daki sinek-duet/assets/raw/ altına kopyalanmalılar.
- files.upload(), Colab Secrets (userdata) ve serve_kernel_port_as_iframe gibi Colab web arayüzüne bağlı özellikler VS Code'da çalışmayabilir; önce dene. Çalışmazsa neuPrint token'ını getpass ile çalışma anında iste ve hiçbir yere kaydetme; oynatıcıyı Gradio share bağlantısıyla göster ya da player/ paketini yerel klasöre indirip aç. Şu an neuPrint token'ım yok; Feather dosyalarıyla ilerle.
- Oturumum kopabilir; her hücre kaldığı yerden devam edebilecek şekilde yazılsın.
- Bu mesajda yalnızca Aşama 0'ı yap: donanımı ölç, Drive'ı bağla, verileri indir, veri sözlüğünü ve hücre tipi eşlemesini çıkar, sonra dur ve raporla.
