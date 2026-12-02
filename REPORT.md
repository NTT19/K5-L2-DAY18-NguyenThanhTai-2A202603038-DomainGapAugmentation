# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603038
Link fork GitHub: https://github.com/NTT19/K5-L2-DAY18-NguyenThanhTai-2A202603038-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (GPU T4, device 0)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Sau khi rà soát thủ công toàn bộ 24 ảnh thật dùng để so cấu hình (`test_real`) và 30 ảnh thật dùng để huấn luyện (`real_train`) bằng công cụ offline rồi kiểm tra qua lệnh `python scripts/lab.py labels`, kết quả đối chiếu với nhãn gán sẵn của YOLO26x như sau:
- Tập `test_real` (24 ảnh): tổng cộng **108 `car`, 25 `person`** — so với nhãn gán sẵn: **giữ nguyên 129, chỉnh 2, thêm 2, xóa 12**.
- Tập `real_train` (30 ảnh): tổng cộng **165 `car`, 13 `person`** — so với nhãn gán sẵn: **giữ nguyên 173, chỉnh 0, thêm 5, xóa 4**.

Các lỗi phổ biến của nhãn gán sẵn YOLO26x gồm: gán nhầm người đang đi xe đạp/xe máy thành `person` hoặc gán thừa các vật ở xa nhỏ hơn ngưỡng 12×12 pixel (ví dụ ở ảnh `r011.jpg` phải xóa 2 box `person` và 1 box `car` không đúng quy tắc, chỉnh lại 1 box `car` cho sát phần nhìn thấy và thêm 1 `person`; tương tự ở `r031.jpg` xóa 1 `car`, 1 `person` và chỉnh 1 box `car`), đồng thời bỏ sót các vật thể bị che khuất một phần hoặc đứng trong vùng tối (ví dụ ở `r058.jpg` phải bổ sung thêm 2 `person` và 1 `car` bị model bỏ sót). Trường hợp khó quyết định nhất khi rà nhãn là các xe đỗ nối đuôi nhau hoặc bị che khuất sâu ở xa gần ngưỡng kích thước 12×12 pixel (chẳng hạn trong `r067.jpg` và `r011.jpg`), cần phóng to kỹ để xác định phần nhìn thấy có đủ diện tích tối thiểu và có tách biệt rõ ràng hay không trước khi giữ hoặc xóa box.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 65.3

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 49.8 | 63.0 | 36.5 | 90.7 |
| synth_only | 30.2 | 38.0 | 22.5 | 95.5 |

Mô hình `synth_only` (huấn luyện hoàn toàn trên 448 ảnh CARLA) đạt **95.5 AP50** trên tập `test_synth` nhưng tụt mạnh xuống chỉ còn **30.2 AP50** trên tập `test_real` (chênh lệch **65.3 điểm AP50**), với Recall chỉ đạt 24.8% (bỏ sót phần lớn vật thể, đặc biệt là lớp `person` chỉ đạt 22.5 AP50). Trong khi đó, `real_only` chỉ dùng 30 ảnh thật đã đạt 49.8 AP50 trên ảnh thật.

Quan sát ảnh `results/synth_only_misses.jpg`, ở ảnh `r028.jpg` mô hình `synth_only` bỏ sót toàn bộ các xe và người đi bộ — kể cả chiếc SUV màu trắng cỡ lớn bị cắt một phần ở mép phải khung hình lẫn hàng xe đỗ và người đi bộ qua đường trong vùng ngược sáng bóng cây; tương tự ở ảnh `r019.jpg`, mô hình bỏ sót chiếc bán tải ngay phía trước làn đường, hai xe màu trắng đỗ nối tiếp che khuất nhau bên phải và người đi bộ trong bóng râm lề trái. Nguyên nhân chính đến từ sự khác biệt rõ rệt giữa hai domain: ảnh thật từ camera hành trình có ánh sáng ngược sáng gắt, bóng cây loang lổ, phản chiếu kính lái, mật độ xe đỗ chồng lấn phức tạp và nhiều kiểu dáng xe/người kích thước nhỏ, trong khi ảnh mô phỏng CARLA có bề mặt render mượt, ánh sáng đồng đều hơn và bố cục đường phố sạch, ít vật bị che khuất phức tạp hơn.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Quá trình thử nghiệm được thực hiện theo nguyên tắc thay đổi có kiểm soát từ dữ liệu đến augmentation đơn giản và nâng cao (tất cả chạy cố định `seed = 0`, theo dõi bảng `compare` và soát ảnh `*_batch.jpg`, `*_augmented.jpg`, `*_misses.jpg` sau mỗi lượt):

1. **`thu1` (`real: 1`, `synth: 200` không lọc, 400 bước, `imgsz: 480`, `freeze: 10`)**:
   - *Giả thuyết*: Bổ sung 200 ảnh mô phỏng CARLA vào 30 ảnh thật sẽ giúp model có thêm mẫu đa dạng để cải thiện AP50 trên ảnh thật so với `real_only` (49.8).
   - *Kết quả*: AP50 thật tăng nhẹ từ **49.8 → 52.2** (+2.4), trong đó `car` tăng 63.0 → 68.4 nhưng `person` hơi giảm (36.5 → 35.9) và Recall giảm (57.1 → 54.1).
   - *Quyết định*: Ảnh thật chỉ chiếm 30/230 (~13%) và 200 ảnh synth chứa cả ban đêm/sương mù khác xa `test_real` ban ngày. Lượt sau sẽ giảm lượng synth, lọc theo thời tiết và tăng tỉ lệ ảnh thật.

2. **`thu2` (`real: 3` = 90 lượt ảnh thật, `synth: 100` lọc `night: 0, fog: 0`, chưa augmentation, 400 bước)**:
   - *Giả thuyết*: Giảm lượng synthetic từ 200 xuống 100 ảnh ban ngày không sương mù (`night=0, fog=0`, chọn từ 224 ảnh hợp lệ trong `data/synth.csv`) và lặp ảnh thật 3 lần (tỉ lệ 90 thật : 100 synth) sẽ cân bằng hai domain tốt hơn.
   - *Kết quả*: AP50 thật đạt **50.2** (`car` 60.6, `person` tăng từ 35.9 → **39.8**, Precision tăng lên 74.0).
   - *Quyết định*: Tỉ lệ cân bằng và lọc ban ngày đã giúp `person` cải thiện rõ, nhưng do lặp ảnh thật 3 lần không có biến đổi nên model dễ học thuộc 30 ảnh thật. Lượt sau giữ nguyên dữ liệu này và bật riêng **augmentation đơn giản**.

3. **`thu3` (dữ liệu `thu2` + chỉ augmentation đơn giản: `fliplr: 0.5, hsv_h: 0.015, hsv_s: 0.5, hsv_v: 0.4, translate: 0.1, scale: 0.4`, 600 bước)**:
   - *Giả thuyết*: Bật riêng các phép biến đổi hình học nhẹ và màu sắc/ánh sáng (HSV) giúp 90 lượt ảnh thật và 100 ảnh synth đa dạng hơn về điều kiện chiếu sáng và kích thước vật thể mà không phá vỡ phối cảnh đường phố.
   - *Soát ảnh (`results/thu3_batch.jpg`)*: Các ảnh thật (`r061.jpg`, `r057.jpg`, `r052.jpg`, `r060.jpg`) và ảnh CARLA (`m060.jpg`, `m094.jpg`, `m063.jpg`) giữ nguyên bố cục đường phố tự nhiên, vật thể nhìn rõ và các box `car`/`person` bám sát đúng biên vật thể sau thu phóng/dịch chuyển.
   - *Kết quả*: Nhảy vọt lên **63.4 AP50** (**+13.6** so với `real_only`), `car` đạt **72.2**, `person` tăng mạnh lên **54.5** (+18.0 so với `real_only`), Recall 62.4, Precision 78.3. Xem `results/thu3_misses.jpg`, model đã phát hiện được đa số xe lớn và người đi bộ ở `r028.jpg`, `r019.jpg`, `r020.jpg`, chỉ còn sót một số vật rất nhỏ hoặc bị che khuất sâu trong dãy xe đỗ.
   - *Quyết định*: Augmentation đơn giản cực kỳ hiệu quả; lượt tiếp theo thử bổ sung **augmentation nâng cao** (`mosaic`) để kiểm tra có cải thiện thêm vật nhỏ/che khuất không.

4. **`thu4` (từ `thu3` + bật augmentation nâng cao `mosaic: 0.8`, tăng lên 800 bước)**:
   - *Giả thuyết*: Ghép 4 ảnh bằng `mosaic: 0.8` cùng 800 bước (để tránh `close_mosaic` tắt quá sớm) sẽ giúp model làm quen với vật thể nhỏ và bị cắt mép.
   - *Soát ảnh (`results/thu4_batch.jpg`)*: Việc ghép 4 khung hình cắt lẫn ảnh thật và CARLA (`r061.jpg`, `r060.jpg`, `m060.jpg`) phá vỡ phối cảnh mặt đường, làm nhiều vật thể `person` vốn đã nhỏ càng bị thu nhỏ hoặc cắt đứt ở đường ghép.
   - *Kết quả*: AP50 thật giảm mạnh từ **63.4 → 51.8** (`car` 67.7, `person` tụt về 35.8).
   - *Quyết định*: `mosaic: 0.8` không phù hợp ở độ phân giải 480 trên tập ít ảnh thật; lượt sau thử kết hợp thêm **augmentation nâng cao offline** (chuyển phong cách màu `fda` + dán vật thể `paste_car`/`paste_person`) để thu hẹp domain gap màu sắc và tăng mẫu vật nhỏ.

5. **`thu5` (từ `thu4` + `offline`: `copies: 1, apply_to: "synth", style: "fda", paste_car: 2, paste_person: 3, blur: 0.8, jpeg: 25`, 1000 bước)**:
   - *Giả thuyết*: Dùng FDA mượn phổ màu ảnh thật cho 100 bản sao synth kèm dán thêm `car`/`person` nhỏ và thêm mờ/nén JPEG sẽ giúp ảnh mô phỏng gần camera thật hơn.
   - *Soát ảnh (`results/thu5_augmented.jpg`)*: Đối chiếu ảnh gốc (trái) và ảnh biến đổi (phải), FDA tạo ra quầng màu/artifact loang khá rõ ở vùng bầu trời và chuyển sáng–tối, còn các vật thể dán thêm có độ sắc nét và bóng đổ chưa thật tự nhiên so với nền; tuy nhiên box và nhãn đi kèm vẫn khớp vật thể.
   - *Kết quả*: AP50 thật phục hồi từ **51.8 → 55.0** (`car` 69.2, `person` 40.8, Recall 61.7), nhưng vẫn thấp hơn `thu3` (63.4).
   - *Quyết định*: Thử tăng độ phân giải và mở khóa backbone ở lượt cuối để xem mô hình có khai thác tốt hơn dữ liệu đã augment hay không.

6. **`thu6` (từ `thu5` + tăng `imgsz: 640`, mở khóa `freeze: 0`, 1200 bước)**:
   - *Giả thuyết*: Tăng kích thước ảnh đầu vào lên 640 và fine-tune toàn bộ backbone (`freeze: 0`) giúp mô hình trích xuất đặc trưng tốt hơn cho vật nhỏ và thích nghi sâu hơn với ảnh thật.
   - *Kết quả*: AP50 thật tiếp tục tăng từ **55.0 → 58.9** (`car` đạt mức cao nhất **72.7**, `person` tăng lên 45.1, Precision 74.5), nhưng tổng thể vẫn kém `thu3` (63.4) do ảnh hưởng tiêu cực từ `mosaic: 0.8` và nhiễu màu của FDA còn tồn tại trên lớp `person`.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 49.8 | 63.0 | 36.5 | 57.1 | 72.4 | 90.7 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 30.2 | 38.0 | 22.5 | 24.8 | 78.6 | 95.5 |
| thu3 | 90+100+0 | 600 | 480 | 10 | 63.4 | 72.2 | 54.5 | 62.4 | 78.3 | 100.0 |
| thu6 | 90+100+100 | 1200 | 640 | 0 | 58.9 | 72.7 | 45.1 | 61.7 | 74.5 | 99.6 |
| thu5 | 90+100+100 | 1000 | 480 | 10 | 55.0 | 69.2 | 40.8 | 61.7 | 71.9 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 52.2 | 68.4 | 35.9 | 54.1 | 72.0 | 99.8 |
| thu4 | 90+100+0 | 800 | 480 | 10 | 51.8 | 67.7 | 35.8 | 58.6 | 71.6 | 100.0 |
| thu2 | 90+100+0 | 400 | 480 | 10 | 50.2 | 60.6 | 39.8 | 55.6 | 74.0 | 99.8 |

**Cấu hình đã chọn**: **`thu3`** (`real: 3`, `synth: 100` lọc `night: 0, fog: 0`, augmentation đơn giản gồm `fliplr: 0.5, hsv_h: 0.015, hsv_s: 0.5, hsv_v: 0.4, translate: 0.1, scale: 0.4`, `iterations: 600`, `imgsz: 480`, `freeze: 10`). Cấu hình này đạt **63.4 AP50** trên tập `test_real`, **cải thiện +13.6 điểm AP50 so với baseline `real_only` (49.8)** (trong đó `car` tăng +9.2 điểm từ 63.0 lên 72.2 và `person` tăng +18.0 điểm từ 36.5 lên 54.5, đồng thời Recall tăng lên 62.4 và Precision đạt mức cao nhất 78.3). Kết quả cho thấy việc cân bằng tỉ lệ ảnh thật/mô phỏng, lọc ảnh CARLA ban ngày không sương mù sát với điều kiện ảnh thật, kết hợp augmentation đơn giản giữ nguyên phối cảnh đường phố hiệu quả hơn rõ rệt so với việc dùng `mosaic: 0.8` mạnh hoặc FDA gây nhiễu màu.

**Giới hạn của bằng chứng**: Tất cả các lượt thử nghiệm đều được so sánh và chọn lọc trên cùng một tập `test_real` rất nhỏ gồm **24 ảnh** (chỉ có 25 mẫu `person` và 108 mẫu `car`) và chạy trên một `seed = 0` duy nhất. Do cỡ mẫu đánh giá nhỏ, chỉ cần 1–2 dự đoán đúng/sai thay đổi trên lớp `person` cũng có thể làm AP50 biến động vài điểm, dẫn đến nguy cơ thiên lệch chọn cấu hình (selection bias / overfitting vào 24 ảnh `test_real`). Vì vậy, hiệu năng thực tế của `thu3` trên tập chấm riêng của Coach có thể chênh lệch so với mức +13.6 AP50 đo được ở đây, và nếu có thêm thời gian nên kiểm chứng độ ổn định qua nhiều seed khác nhau cũng như thử kết hợp riêng `thu3` với `imgsz: 640` không dùng `mosaic`.
