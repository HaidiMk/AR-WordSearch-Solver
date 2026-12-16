# Real-Time AR Word Search Solver (Classical Computer Vision)

مشروع مقرر الرؤية الحاسوبية — جامعة دمشق، كلية الهندسة المعلوماتية، قسم الذكاء الصنعي.  
يعتمد حصراً على خوارزميات **Classical Computer Vision** باستخدام `Python + OpenCV + NumPy`.

## التثبيت (Installation)

```bash
pip install -r requirements.txt
```

## التشغيل — المرحلة T1 (Video Pipeline & Preprocessing)

### 1. تشغيل على كاميرا اللابتوب:
```bash
python -m ar_wordsearch --source 0 --words words.txt
```
*(أضف `--mirror` إذا كانت كاميرا الويب تعكس الصورة، وأضف `--debug` لعرض صورة الـ Adaptive Binary بجانب الفيديو).*

### 2. تشغيل على كاميرا الموبايل:
- **عبر DroidCam / Iriun (USB أو Wi-Fi):** تظهر ككاميرا إضافية برقم `1`:
  ```bash
  python -m ar_wordsearch --source 1 --words words.txt
  ```
- **عبر تطبيق IP Webcam (Android) على نفس شبكة Wi-Fi:**
  ```bash
  python -m ar_wordsearch --source http://192.168.x.x:8080/video --words words.txt
  ```

### 3. تشغيل على ملف فيديو أو مجلد صور:
```bash
python -m ar_wordsearch --source path/to/video.mp4 --words words.txt
python -m ar_wordsearch --source snapshots/ --words words.txt --loop
```

### مفاتيح التحكم أثناء التشغيل: 
- `q` أو `Esc`: خروج.
- `Space` أو `p`: إيقاف مؤقت / متابعة.
- `s`: حفظ لقطة شاشة (Snapshot) داخل مجلد `snapshots/` (لحفظ الـ 10 لقطات المطلوبة في T1).
- `d`: تفعيل / إيقاف وضع Debug Mode.
- `r`: إعادة تصفير عدّاد الـ FPS والمؤقتات.
- إغلاق النافذة بزر X يوقف البرنامج أيضاً.

أسماء اللقطات تحوي معرّف الجلسة: `snap_<session>_<count>.png` لتفادي تكرار الأسماء بين جلسات التشغيل.

## الدقة المعتمدة

كل الإطارات تُحوَّل إلى **1280×720** (المطلوب في المشروع) قبل أي معالجة، حتى لو كانت الكاميرا أو الصور بدقة أعلى.
عند بدء التشغيل يطبع البرنامج الدقة التي تُرجعها الكاميرا فعلاً.

## تشغيل تجارب T1 (القياسات والرسوم للتقرير)

```bash
python experiments/t1_experiments.py --image path/to/example_2.jpg --snapshots snapshots --out-dir results
```

- `--image`: صورة لتجربة فلاتر الضجيج.
- `--snapshots`: مجلد اللقطات الحقيقية (اختياري) لقياس نسبة الحبر على ظل حقيقي.
- المخرجات: `results/t1_report.html` وملفات CSV/JSON وصور PNG.
- مقياس Otsu مقابل Adaptive يُحسب على **لوحة مُولَّدة بقناع حبر معروف** (Ground Truth) وليس على صورة بلا إجابة صحيحة.

## تشغيل اختبارات الوحدة (Unit Tests)

```bash
python -m unittest discover -s tests -v
```

---

## T1: القياسات المطلوبة وكيف تُنفَّذ

كل الملفات الناتجة تُولَّد بتشغيلكم أنتم في مجلد `results/` ولا تُسلَّم جاهزة.

### 1) الأداء: Median FPS ≥ 15 عند 1280×720
```bash
python experiments/t1_performance.py --source 0 --frames 300 --tag laptop_webcam
python experiments/t1_performance.py --source http://<IP>:8080/video --frames 300 --tag phone_ipcam
python experiments/t1_performance.py --source video.mp4 --frames 300 --loop
```
- الحلقة بلا عرض، فلا يدخل زمن `imshow` في القياس. أول 10 إطارات تُهمل.
- `capture_ms` = `VideoSource.read()`؛ `process_ms` = `preprocess_frame()`؛ `total_ms` = مجموعهما.
- **Median FPS** = وسيط عدد الإطارات في كل نافذة زمنها ثانية. وُجد أن الوسيط لكل إطار (1/الفاصل) يتضخم مع الكاميرات التي تسلّم الإطارات على دفعات، لذلك يُحفظ فقط كحقل `median_fps_per_frame` للمقارنة.
- المخرجات: `results/t1_performance.json` و`t1_performance.csv` وزمن كل إطار في `t1_performance_frames_<tag>.csv`.
- `live_camera_verified` يكون YES فقط لكاميرا أو بث IP.

### 2) مقارنة الفلاتر وأثرها على الحروف وزمنها
```bash
python experiments/t1_experiments.py --image Examples/example_2.jpg --snapshots snapshots --out-dir results   # PSNR + الزمن + Otsu/Adaptive + Motion Blur
python experiments/t1_readability.py --out-dir results                                                        # أثر الفلاتر على قابلية قراءة الحروف
```
- القراءة هنا = عزل الحرف فقط (مكوّن متصل واحد بشكله وثقوبه) على لوحات حروف معروفة مُولَّدة. T3 غير منفّذ، فلا توجد «دقة تعرّف».

### 3) العروض الحية (نافذة لكل طلب)
```bash
python experiments/t1_live_demo.py --demo filters --source snapshots
python experiments/t1_live_demo.py --demo threshold --source snapshots
python experiments/t1_live_demo.py --demo motion_blur --source snapshots
```

### 4) الاختبار الحي واللقطات
- شغّلوا `python -m ar_wordsearch --source 0 --words words.txt` وكبسوا `s` لحفظ لقطة بكل حالة (دوران، مسافة، إضاءة، ظل، حركة).
- سجّلوا ظروف كل لقطة في `labels.csv` (الزاوية والمسافة يفضّل أن تكون مقاسة لا تقديرية).
- قياس **دقة القراءة** على اللقطات يتم بعد T3.

### حدود معروفة
- لوحات الحروف المرجعية صناعية، وتنوع خطوطها محدود بما يرسمه OpenCV المثبّت.
- `snapshots/old/` لقطات خام بلا توثيق.

---

## المرحلة T2 — Grid Detection and Perspective Transform

يتم تنفيذ T2 بالكامل بخوارزميات **Classical Computer Vision** (OpenCV + NumPy) بالاستفادة من اللابات:
- **Lab 2–3:** `Background Normalization` (للظل الجزئي)، `Morphological Dilation` (لإغلاق انقطاع الإطار عند القلم/الاهتزاز)، و`Morphological Opening` (لكشف وإزالة خطوط الخلايا الداخلية إن وُجدت).
- **Lab 4:** تحليل التكرار الدوري على الـ **Projection Profile** (ارتباط طيفي عند التردد $N \in [8, 16]$ + فحص الوديان بين الحروف) لتجنب خطأ التوافقيات.
- **Lab 5:** `findContours` و`approxPolyDP` و`convexHull` و`isContourConvex` و`warpPerspective`.
- **Lab 6:** `cornerSubPix` لتحسين الزوايا بدقة Sub-pixel، ومصفوفتي Homography ($H$ و$H^{-1}$) لإسقاط مراكز الخلايا وبناء `GridMap` وجيرانها الثمانية.

### الملفات المضافة/المعدّلة في T2
- `ar_wordsearch/grid_map.py`: بنية `Cell` و`GridMap` (صف، عمود، المركز المفرود، المركز في الصورة الأصلية عبر $H^{-1}$، والجيران الثمانية).
- `ar_wordsearch/grid_detector.py`: كشف الرباعيات المحدّبة على النسخة المصغّرة، ترتيب الزوايا عند أي دوران، تحسينها بـ `cornerSubPix`، عدّ الصفوف والأعمدة، الرفض (`None`)، والـ Perspective Warp بخلايا مربّعة.
- `ar_wordsearch/__main__.py`: ربط مرحلة `grid_detect` مع الحلقة المباشرة وعرض الشبكة المفرودة ومراكز الخلايا في وضع `--debug`.
- `tests/test_t2.py`: اختبارات وحدة لـ T2.
- `experiments/t2_experiments.py`: تقييم T2 على اللقطات والأمثلة وتوليد CSV/JSON وصور الـ Warp والـ Projection Profile.

### أوامر التشغيل والتحقق لـ T2
```bash
# 1) اختبارات الوحدة (T1 + T2)
python -m unittest discover -s tests -v

# 2) تقييم T2 على اللقطات والأمثلة (يولّد النتائج في results/t2/)
python experiments/t2_experiments.py --sources snapshots Examples --out-dir results/t2

# 3) التشغيل المباشر مع عرض الشبكة المفرودة ومراكز الخلايا
python -m ar_wordsearch --source snapshots --words words.txt --loop --debug
python -m ar_wordsearch --source 0 --words words.txt --debug
```

---

## المرحلة T3 — Letter Recognition and Word Search

تعتمد T3 حصراً على خوارزميات **Classical Computer Vision** (OpenCV + NumPy دون أي ML/DL/OCR):
- **قراءة الحروف (`ar_wordsearch/letter_reader.py`):**
  - تطبيع إضاءة وإزالة الإطار الخارجي والخطوط الداخلية (`binarize_warped_grid`)، ثم عزل الحرف بـ `Connected Components` (`segment_letter_component`) وتوحيد حجمه وموضعه مع حفظ نسبة أبعاده (`normalize_glyph`).
  - بنك قوالب `A–Z` بـ **7 خطوط مميزة** ($\ge 4$ خطوط مطلوبة: `DejaVuSans-Bold`, `DejaVuSans`, `DejaVuSansMono-Bold`, `DejaVuSerif-Bold`, `Arial/Liberation-Bold`, `Hershey-Simplex`, `Hershey-Duplex`).
  - مطابقة قوالب `NCC` (مكافئة لـ `cv2.TM_CCOEFF_NORMED`) مع **ميزات ثانوية كلاسيكية** (عدد الثقوب `RETR_CCOMP`، نسبة الأبعاد `Aspect Ratio`، التناظر الأفقي، الساق اليسرى، والزوايا) لفصل الحروف المتشابهة مثل `D/O/Q` و`I/L`، وإرجاع الحرف و`Confidence` و**أفضل 3 مرشّحين (`Top-3`)**.
- **محرك البحث وحسم الاتجاه (`ar_wordsearch/word_search.py`):**
  - بحث دقيق (`Exact`) في الاتجاهات الثمانية يدعم الكلمات المتكررة والمتقاطعة والـ **Palindrome** دون تكرار.
  - بحث متسامح (`Tolerant Search`) يسمح بـ 1–2 استبدال من `Top-3` فقط في الخلايا منخفضة الثقة مع حماية صارمة تمنع الإيجابيات الكاذبة على الكلمات غير الموجودة (مثل `ROBOT`).
  - تجربة الدورانات الأربع للشبكة (`solve_best_orientation`) واختيار الاتجاه بعدد الكلمات المكتشفة مع إرجاع الإحداثيات إلى شبكة T2 (`unrotate_cell`) لرسم الخطوط عبر $H^{-1}$.

### أوامر التشغيل والتحقق لـ T3
```bash
# 1) اختبارات الوحدة الكاملة (T1 + T2 + T3)
python -m unittest discover -s tests -v

# 2) تجارب T3: Confusion Matrix + تحليل الأخطاء + البحث عن الكلمات (تحفظ في results/t3/)
python experiments/t3_experiments.py --words words.txt --out-dir results/t3

# 3) التشغيل الحي مع رسم الخطوط الملونة فوق الكلمات وشريط الحالة ومصفوفة الحروف في Debug
python -m ar_wordsearch --source snapshots --words words.txt --loop --debug
python -m ar_wordsearch --source http://<IP>:8080/video --words words.txt --debug
python -m ar_wordsearch --source 0 --words words.txt --debug
```

---

## المرحلة T4 — Tracking & Robustness (Real-Time $\ge 15$ FPS)

تنقل T4 النظام من القراءة المتكررة على كل إطار إلى تشغيل حي سلس ومستقر عبر **Classical CV** فقط (`ar_wordsearch/tracker.py`):
- **آلة الحالات الخمس (`TrackingState`):** `SEARCH → LOCK → READ → TRACK ↔ LOST → SEARCH`.
- **تقليص الكشف الكامل إلى $\le 20\%$ من الإطارات:** بعد تثبيت الشبكة وقراءتها، يعمل التتبّع في `TRACK` عبر **Pyramidal Lucas-Kanade Optical Flow** (`cv2.calcOpticalFlowPyrLK`) على الإطار المصغّر `640×360` مع ترشيح `Forward-Backward` وحساب **RANSAC Homography** مباشرةً من الإحداثيات القانونية للشبكة (بلا انجراف تراكمي `Drift`، وبلا استدعاء T2 أو T3).
- **بوابة الاهتزاز (`Motion Blur Gate`):** فحص مزدوج لحدة الشبكة عبر تباين Laplacian (`min_warped_blur = 65.0`) وتناظر تدرّجات Sobel الاتجاهية (`min_grad_axis_ratio = 0.40`) لرفض الإطارات المهتزة قبل تشغيل `LetterReader`.
- **التصويت الزمني (`TemporalLetterVoter`):** دمج مرشّحي `Top-3` عبر 3 إطارات حادة داخل `READ` (مع حسم الاتجاه مرة واحدة فقط) للقضاء على أخطاء القراءة اللحظية.
- **منع الاهتزاز (`Adaptive Anti-Jitter EMA`):** تنعيم تكيّفي للزوايا يخمد الارتعاش عند الثبات ويبقى فورياً بلا تأخير عند الحركة السريعة.
- **مقاومة التغطية والاستعادة السريعة (`Occlusion & Re-Acquisition`):** تحمّل تغطية جزئية $\ge 25\%$ عبر `RANSAC` وتجديد النقاط، وعند الفقدان الكامل (`LOST`) تُستعاد الرقعة نفسها فوراً بـ **ORB + BFMatcher + RANSAC** دون إعادة قراءة الحروف.

### أوامر التشغيل والتحقق لـ T4
```bash
# 1) اختبارات الوحدة الكاملة (T1 + T2 + T3 + T4 — 44 اختباراً)
python -m unittest discover -s tests -v

# 2) تجارب T4 الكمية والرسوم (السرعة، نسبة الكشف <=20%، الجيتر، التغطية، أصغر حجم خلية)
python experiments/t4_experiments.py --words words.txt --out-dir results/t4

# 3) التشغيل الحي (مع التتبّع مفعّلاً افتراضياً — اضغط [t] للمقارنة الحية مع T3، و[r] لتبديل الورقة)
python -m ar_wordsearch --source http://<IP>:8080/video --words words.txt --debug
python -m ar_wordsearch --source 0 --words words.txt --debug
```

---

## المرحلة T5 — AR Projection & Final Integration

تكمل T5 التطبيق كمنظومة **Augmented Reality** متكاملة تعمل بأمر واحد (`ar_wordsearch/ar_overlay.py` + `ar_wordsearch/__main__.py`):
- **طبقة التراكب المخزّنة (`Cached Overlay Layer`):** لوحة BGRA بحجم الشبكة المفرودة (`rows*cell_size × cols*cell_size`) تُرسم عليها خطوط الكلمات السميكة نصف الشفافة بنهايتين مستديرتين (`Rounded Caps`) وبألوان متمايزة ودمج `Porter-Duff` نظيف للتقاطعات، ولا يُعاد رسمها إلا عند تغيّر النتائج (`canvas_rebuild_count == 1` طوال التتبّع).
- **الإسقاط المنظوري (`Inverse Homography Projection`):** نقل الـ Overlay إلى إطار الكاميرا الحي عبر `cv2.warpPerspective(H_inv)` مقصوراً على المربع المحيط بالشبكة (`ROI`) مع دعم كامل لخيار `--mirror` لكاميرات الويب المعكوسة وتنعيم الـ Pose عبر الزمن.
- **حجب الخطوط عند اليد والقلم (`Occlusion Masking`):** قناع حجب كلاسيكي مقاوم للإضاءة والظلال يدمج فرق اللونية في فضاء `Lab` بعد موازنة بياض الورقة، وكشف لون البشرة المطبّع في `YCrCb`، وانخفاض اللمعان المصحوب بكسر البنية المحلية (`Local NCC`) للقلم الداكن؛ فتتوقف الخطوط الملوّنة عند حافة اليد أو القلم ولا تُرسم فوقهما.
- **قياس دقة الإسقاط (`Corner Reprojection Error`):** دالتا `compute_corner_reprojection_error` و`compute_roundtrip_reprojection_error` للقياس الكمي لخطأ إعادة الإسقاط عند زوايا الشبكة الأربع، مع شريط حالة مباشر (`Status Bar`) ومفاتيح `[d]` للـ Debug و`[r]` للـ Reset و`[t]` لتبديل التتبّع و`[o]` لتبديل قناع الحجب.

### أوامر التشغيل والتقييم النهائي (T1–T5)
```bash
# 1) تشغيل التطبيق المتكامل بأمر واحد
python -m ar_wordsearch --source 0 --words words.txt
python -m ar_wordsearch --source 0 --words words.txt --mirror          # لكاميرات الويب المعكوسة
python -m ar_wordsearch --source http://<IP>:8080/video --words words.txt --debug

# 2) تشغيل جميع اختبارات الوحدة (50 اختباراً: T1 + T2 + T3 + T4 + T5)
python -m unittest discover -s tests -v

# 3) تشغيل تجارب T5 (Reprojection Error، قناع الحجب باليد/القلم، أقصى زاوية إمالة 3D)
python experiments/t5_experiments.py --words words.txt --out-dir results/t5
```
