# PDF Hujjatlardan Ma'no Bo'yicha Qidiruv Tizimi (Django)

Ushbu loyiha o'zbek tilidagi PDF hujjatlar ichidan so'zma-so'z emas, balki **ma'no (semantika)** va **kalit so'zlar** uyg'unligida qidiruvni amalga oshiruvchi veb-ilova hisoblanadi. Ilova REST API ishlatmasdan, faqat **Django** va shablonlar (`templates/index.html`) orqali bitta sahifada ishlaydi.

---

## 1. Ishga tushirish yo'riqnomasi

### 1.1. Muhitni tayyorlash va kutubxonalarni o'rnatish

Virtual muhitni faollashtiring va kerakli kutubxonalarni o'rnating:

```bash
python -m venv .venv
source .venv/bin/activate   # Linux / macOS
# .venv\Scripts\activate    # Windows

pip install -r requirements.txt
pip install django pymupdf torch rank-bm25 sentence-transformers transformers numpy
```

> **Eslatma:** Birinchi ishga tushirishda `BAAI/bge-m3` va `BAAI/bge-reranker-v2-m3` modellari HuggingFace'dan yuklab olinadi (har biri ~2.3 GB). Ularni oldindan yuklab olish uchun:

```bash
hf download BAAI/bge-m3
hf download BAAI/bge-reranker-v2-m3
```

### 1.2. Serverni ishga tushirish

Loyiha ildizida (`NationalSTAT` va `manage.py` joylashgan katalogda) quyidagi buyruqni bajaring:

```bash
python manage.py migrate      # faqat birinchi marta: ma'lumotlar bazasini yaratadi
python manage.py runserver
```

Brauzerda http://127.0.0.1:8000 manzilini oching:

1. Sahifa markazidagi qidiruv maydoniga so'z yoki ibora kiriting.
2. **PDF fayllarni yuklash uchun bosing** maydoni orqali bir yoki bir nechta `.pdf` faylni tanlang.
3. Kerak bo'lsa, **Reranker (aniq qayta saralash)** belgisini qoldiring yoki o'chiring.
4. **Qidirish** tugmasini bosing. Yuklangan fayllarni ro'yxatdagi **Olib tashlash** tugmasi orqali o'chirish mumkin.

---

## 2. Qanday yondashuv tanlandi va nima uchun?

Tizimda ikki bosqichli **gibrid qidiruv (Hybrid Retrieval + Cross-Encoder Reranking)** yondashuvi qo'llanilgan.

### 1-bosqich — Nomzodlarni tezkor tanlash (BGE-M3 + BM25)

- **Semantik qidiruv (`BAAI/bge-m3`):** So'rov va matn bo'laklari (120 so'zli parchalar, 40 so'z ustma-ustlik bilan) vektor ko'rinishga o'tkaziladi. Bu foydalanuvchi so'rovida boshqa so'zlar ishlatilgan bo'lsa ham, ma'nosi bir xil joylarni topishga yordam beradi (masalan, *"ishdan ketmoqchiman"* → *"mehnat shartnomasini bekor qilish"*).
- **Kalit so'z qidiruvi (`BM25Okapi`):** Aniq atamalar, qisqartmalar, raqamlar yoki o'ziga xos so'zlar uchrashganda yuqori natija beradi. O'zbek tilidagi qo'shimchalarni hisobga olish uchun so'zlarning dastlabki 5 harfi (`w[:5]`) va stop-so'zlar filtri ishlatiladi.
- **Kirill–Lotin normalizatsiyasi:** Kirill alifbosidagi matnlar lotinga o'giriladi va turli apostroflar yagona `'` ko'rinishiga keltiriladi.

### 2-bosqich — Aniq qayta saralash (`BAAI/bge-reranker-v2-m3`)

- Birinchi bosqichdan chiqqan eng yaxshi semantik (20 ta) va kalit so'z (10 ta) nomzodlar birlashtiriladi.
- Reranker modeli har bir `(so'rov, parcha)` juftligini birgalikda tahlil qilib, yakuniy moslik bahosini chiqaradi.

### Nima uchun bu yondashuv tanlandi?

Faqat vektor qidiruv ba'zida aniq termin/so'zni o'tkazib yuboradi, faqat BM25 esa sinonim va ma'noni tushunmaydi. Ikkalasini birlashtirib, ustidan Reranker bilan qayta baholash qidiruv aniqligini sezilarli oshiradi.

---

## 3. O'xshashlik foizi qanday hisoblanadi?

Natija kartochkasida ko'rsatiladigan foizlar quyidagicha hisoblanadi:

- **Vektor (V: ...%):** So'rov vektori va parcha vektori orasidagi kosinus o'xshashlik (0 dan 1 gacha kesilgan qiymat `np.clip(..., 0, 1)`) foizga o'girilib (`* 100`, 1 kasr xonagacha yaxlitlab) ko'rsatiladi.
- **Kalit so'z (K: ...%):** Har bir so'rov uchun BM25 ballari shu so'rov bo'yicha olingan eng katta BM25 balliga bo'linadi (`bm / bm.max()`) va foizda ko'rsatiladi (`* 100`).

**Asosiy moslik foizi** (yuqori o'ngdagi yashil ko'rsatkich):

- **Reranker yoqilgan holatda:** `bge-reranker-v2-m3` modelining logits qiymatiga sigmoid funksiyasi (`torch.sigmoid(logits)`) qo'llanadi. Natijadagi 0..1 oralig'idagi ehtimollik/moslik bahosi 100 ga ko'paytirilib ko'rsatiladi.
- **Reranker o'chirilgan holatda:** `0.7 * semantic + 0.3 * keyword` formulasi asosida hisoblanadi.

> **Muhim jihat:** Reranker sigmoid qiymati klassifikatsiya/relevantlik ehtimoli bo'lgani sababli, so'rov va matn o'rtasidagi bog'liqlik juda kuchli bo'lmaganda past foizlar (masalan, 0.4%–9.5%), to'g'ridan-to'g'ri mos kelganda esa yuqori foizlar (90%+) ko'rinishi mumkin.

---

## 4. Sinov so'rovlari va natijalari (skrinshotlar bilan)

Sinovlar `xodimlar_qollanmasi.pdf` (0.06 MB), `Masofaviy-talim-va-real-vaqt-videooqimlarining-nazariy-asoslari.pdf` (0.35 MB) hamda ayrim sinovda `Davron lot.pdf` (0.63 MB) hujjatlari ustida **Reranker yoqilgan** holda o'tkazildi.

### 4.1. So'rov: `ish haqi qnday hisob;anadi` (imlo xatolari bilan)

**Natija:** #1 o'rinda `xodimlar_qollanmasi.pdf` (4-bet, **1.9%**, V: 57.2% | K: 100.0%) chiqdi — unda oylik maoshni ishlagan kunlarga mutanosib hisoblash, 12% daromad solig'i va 5-sanagacha to'lash tartibi keltirilgan.

**Vaqt:** 75.91 s

![So'rov 1](screenshots/query_1_ish_haqi.jpg)

### 4.2. So'rov: `URL marshrutlarini boshqarish va video yuklash moduli`

**Natija:** #1 o'rinda `Masofaviy-talim-va-real-vaqt-videooqimlarining-nazariy-asoslari.pdf` (5-bet, **99.9%**, V: 74.9% | K: 100.0%) aniq topildi — URL marshrutlar (`/upload`, `/videos`, `/rooms/<uuid>/watch` va h.k.) va video yuklash jarayoni bayon etilgan parcha birinchi o'ringa chiqdi.

**Vaqt:** 62.76 s

![So'rov 2](screenshots/query_2_url_video.jpg)

### 4.3. So'rov: `dam olishga necha kun beriladi`

**Natija:** #1 o'rinda `xodimlar_qollanmasi.pdf` (6-bet, **41.7%**, V: 58.9% | K: 39.7%) — yillik kamida 21 kalendar kunlik asosiy mehnat ta'tili haqidagi bo'lim, #2 o'rinda esa (5-bet, 20.7%) dam olish kunidagi ish va qo'shimcha to'lovlar haqidagi parcha chiqdi.

**Vaqt:** 62.87 s

![So'rov 3](screenshots/query_3_dam_olish.jpg)

### 4.4. So'rov: `boshqa shaharga ishga yuborilganda xarajatlar`

**Natija:** #1 o'rinda `xodimlar_qollanmasi.pdf` (8-bet, **92.1%**, V: 59.3% | K: 100.0%) — xizmat safarlari, yo'l chiptalari, mehmonxona, sutkalik miqdor va hisobot topshirish tartibi aks etgan bo'lim aniq aniqlandi.

**Vaqt:** 61.06 s

![So'rov 4](screenshots/query_4_xizmat_safari.jpg)

### 4.5. So'rov: `ishdan ketmoqchiman, nima qilaman`

**Natija:** #1 o'rinda `xodimlar_qollanmasi.pdf` (13-bet, **9.5%**, V: 64.2% | K: 0.0%) — mehnat shartnomasini o'z xohishiga ko'ra bekor qilish, kamida ikki hafta oldin ogohlantirish va hisob-kitob tartibi topildi. Kalit so'z mosligi 0.0% bo'lishiga qaramay, semantik vektor (64.2%) va reranker to'g'ri paragrafni #1 qilib chiqardi.

**Vaqt:** 51.77 s

![So'rov 5](screenshots/query_5_ishdan_ketish.jpg)

### 4.6. So'rov: `yangi xodimdan qanday hujjatlar so'raladi`

**Natija:** #1 o'rinda `xodimlar_qollanmasi.pdf` (2-bet, **99.1%**, V: 71.1% | K: 100.0%) — pasport/ID-karta, diplom, mehnat daftarchasi, STIR va 3x4 rasm topshirish tartibi aniq chiqdi.

**Vaqt:** 59.73 s

![So'rov 6](screenshots/query_6_yangi_xodim.jpg)

### 4.7. So'rov: `uydan ishlash mumkinmi`

**Natija:** #1 o'rinda `xodimlar_qollanmasi.pdf` (11-bet, **95.9%**, V: 64.9% | K: 100.0%) — masofadan turib ishlash (haftasiga ikki kungacha uydan ishlash, VPN, internet kompensatsiyasi) bandi topildi.

**Vaqt:** 67.59 s

![So'rov 7](screenshots/query_7_uydan_ishlash.jpg)

### 4.8. So'rov: `o'z-o'zini tekshirish uchun javoblar`

**Natija:** 3 ta fayl yuklangan holda (jumladan `Davron lot.pdf` ning 6-beti skanerlangan sahifa sifatida ogohlantirishda ko'rsatildi) #1 o'rinda `Davron lot.pdf` (3-bet, **0.4%**, V: 45.6% | K: 46.4%) — nazorat savollariga qisqa javoblar qismi topildi.

**Vaqt:** 50.35 s

![So'rov 8](screenshots/query_8_ozini_tekshirish.jpg)

---

## 5. Tizim nima uchun sekin ishlaydi?

Sinov skrinshotlarida har bir qidiruv taxminan **50–76 soniya** vaqt olgani ko'rinib turibdi. Buning asosiy sabablari:

- **CPU / cheklangan qurilmada og'ir modellar (BGE-M3 + bge-reranker-v2-m3):** Ikkala model ham katta transformer arxitekturasida ishlaydi. GPU (`cuda`) bo'lmagan holatda (`cpu` yoki ayrim MPS/xotira cheklovlarida) embedding hisoblash va 30 tagacha nomzodni reranker orqali baholash ko'p vaqt oladi.
- **Har bir POST so'rovda `DynamicSearchIndex.build(...)` qayta chaqirilishi:** Foydalanuvchi qidiruv bosganida sahifa qayta yuklanadi va keshdan o'qish, `BM25Okapi` indeksini noldan qurish, so'rovni vektorlash hamda reranker ishga tushirish ketma-ket bajariladi.
- **Sinxron veb-so'rov (`runserver`):** Qidiruv tugaguncha brauzer kutib turadi; katta hujjatlarda yoki bir nechta foydalanuvchi kirganda bu kechikish yanada seziladi.
- **Reranker'da `MAX_SEQ_LEN = 512` va batch hisoblash:** Nomzodlar soni (20 + 10 = 30 tagacha) va matn uzunligi oshgan sari forward o'tishlar vaqti ko'payadi.

---

## 6. Tizim qaysi holatlarda yaxshi ishlamasligi va uni qanday yaxshilash mumkin?

### 6.1. Qaysi holatlarda yaxshi ishlamaydi?

- **Skanerlangan / rasm ko'rinishidagi PDF'lar:** `pymupdf` (`get_text("text")`) faqat raqamli matn qatlamini o'qiydi. Rasmga olingan yoki OCR qilinmagan sahifalar (masalan, `Davron lot.pdf`ning 6-beti) matnsiz sahifa deb topilib, qidiruvga kirmaydi.
- **Juda katta PDF hujjatlar (yuzlab betlar):** Har qidiruvda barcha parchalarni xotiraga yig'ib BM25 qurish va ko'p nomzodlarni reranker'dan o'tkazish sekinlashadi va RAM sarfini oshiradi.
- **Juda qisqa yoki noaniq so'rovlar:** 1–2 so'zli yoki ko'p ma'noli so'rovlarda semantik va kalit so'z ballari bir-biriga yaqin bo'lib, past foizli natijalar chiqishi mumkin.
- **Jadvallar, chizmalar va murakkab formatlash:** Satrlar uzilib yoki ustunlar aralashib o'qilsa, 120 so'zlik bo'laklarda ma'no uzilishi mumkin.

### 6.2. Tizimni qanday yaxshilash mumkin?

- **OCR qo'shish:** Matnsiz sahifalar uchun `pytesseract` yoki boshqa OCR vositasini ulab, skanerlangan sahifalardan ham matn chiqarish.
- **Indeksni sessiya/fayl darajasida keshlash:** Yuklangan fayllar o'zgarmaganda har POST so'rovda `DynamicSearchIndex` va BM25 ni qaytadan yig'masdan, tayyor indeksni keshda saqlash.
- **Yengilroq model yoki kvantlash / GPU:** Imkon bo'lsa `cuda` GPU ishlatish, `RERANK_MODEL` ni o'chirish (`--no-rerank` / checkboxni o'chirish) yoki `SEMANTIC_CANDIDATES` / `KEYWORD_CANDIDATES` sonini kamaytirish.
- **Matn bo'laklashni takomillashtirish:** Sarlavha/bo'limlarga e'tibor berib bo'lish va jadval matnlarini alohida strukturalangan holda ishlash.
