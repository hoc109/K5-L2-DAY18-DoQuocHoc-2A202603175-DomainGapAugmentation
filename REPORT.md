# Báo cáo Day 18

Mã số: 2A202603175

Link fork GitHub: https://github.com/hoc109/K5-L2-DAY18-DoQuocHoc-2A202603175-DomainGapAugmentation

Nơi train và thiết bị (CPU/GPU): Windows, NVIDIA GeForce RTX 4050 Laptop GPU (6 GB). Python 3.12, Ultralytics 8.4.214 và PyTorch 2.6.0 với CUDA 12.4.

Em rà nhãn cho hai tập ảnh thật và xuất hai tệp XML. Sau đó thì chạy thí nghiệm trên máy và soạn bản nháp từ kết quả đã lưu rồi đưa vào báo cáo.

## 1. Dữ liệu và rà nhãn

Em rà 24 ảnh để đánh giá và 30 ảnh để train. Sau khi chốt nhãn, lệnh `labels` cho kết quả như sau.

- Tập đánh giá giữ nguyên 118 khung, chỉnh 12, thêm 12 và xóa 13. Tập này có 112 khung `car` và 30 khung `person`.
- Tập train giữ nguyên 136 khung, chỉnh 11, thêm 20 và xóa 30. Tập này có 150 khung `car` và 17 khung `person`.

Ở `r030.jpg`, em bỏ khung `car` gán nhầm lên nắp ca-pô ở mép dưới ảnh. Ở `r058.jpg`, em thêm ba khung `person` bên phải giao lộ. Riêng `r024.jpg` khó rà hơn vì hai người đi sát nhau và hai khung chồng lên nhau. Khi kiểm tra lại, em xác nhận đổi nhãn khung quanh người bên trái từ `car` sang `person`. [Ảnh rà nhãn đánh giá](results/test_labels.jpg) · [Ảnh rà nhãn train](results/train_labels.jpg)

## 2. Baseline và domain gap

Hai mốc so sánh là `real_only` với 30 ảnh thật và `synth_only` với 448 ảnh CARLA. Cả hai dùng YOLO26n, ảnh đầu vào 480, freeze 10 và mục tiêu 400 bước. Khi đánh giá cùng mô hình `synth_only`, AP50 giảm từ 100.0 trên ảnh mô phỏng xuống 40.1 trên ảnh thật.

Domain gap (điểm AP50): 59.9

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 43.6 | 63.1 | 24.2 | 89.7 |
| synth_only | 40.1 | 49.6 | 30.7 | 100.0 |

Một ví dụ là chiếc xe tải thùng trắng trong `r011.jpg`. Mô hình đặt khung khá sát xe, với IoU khoảng 0.86. Điểm tin cậy chỉ là 0.011, dưới ngưỡng 0.25, nên xe bị tính là bỏ sót. Trong `g001.jpg` và `g012.jpg`, xe mô phỏng thân thấp xuất hiện trên làn đường khá thoáng. Kiểu xe và bối cảnh khác nhau có thể khiến mô hình kém tự tin hơn khi gặp ảnh thật. [Ảnh bỏ sót của synth_only](results/synth_only_misses.jpg)

## 3. Quá trình thử nghiệm

Các lượt dùng chung seed 0, batch 8, kích thước ảnh 480, freeze 10 và mục tiêu 400 bước. Số epoch được làm tròn tùy số ảnh. Em dùng `mix_100` làm mốc cho ba lượt sau để xem riêng tác động của lật ngang, mosaic và lọc ảnh ban ngày.

1. [mix_200](experiments/mix_200.json) thêm 200 ảnh CARLA vào 30 ảnh thật để xem dữ liệu mô phỏng có giúp tăng AP50 trên ảnh thật hay không. Lượt này đạt 48.5, hơn `real_only` 4.9 điểm. Lượt sau giảm số ảnh CARLA để tăng tỷ lệ ảnh thật.
2. [mix_100](experiments/mix_100.json) lấy 100 ảnh đầu trong danh sách 200 ảnh của lượt trước. AP50 tăng 3.0 điểm lên 51.5. Điểm `person` tăng từ 28.5 lên 36.1, còn `car` giảm từ 68.5 xuống 66.9. Em chọn tỷ lệ 30 ảnh thật và 100 ảnh CARLA để thử các thay đổi tiếp theo.
3. [mix_100_flip](experiments/mix_100_flip.json) lật ngang ảnh với xác suất 0.5 để xem mô hình có nhận tốt hơn khi vật thể đổi bên hay không. AP50 chung vẫn là 51.5. Điểm `person` lên 37.7, còn `car` xuống 65.3. Trong `r046.jpg`, chiếc xe ở vùng tối sang bên trái và khung đi theo xe. Khung người trong `train-s-01-0030.jpg` cũng lật theo ảnh. Sau lượt này, em so riêng mosaic với `mix_100`. [Batch gốc](results/mix_100_batch.jpg) · [Batch lật ngang](results/mix_100_flip_batch.jpg)
4. [mix_100_mosaic](experiments/mix_100_mosaic.json) dùng mosaic với xác suất 0.35 để thử các kích cỡ vật thể và bối cảnh khác nhau. AP50 đạt 55.5, hơn `mix_100` 4.0 điểm. Ở ngưỡng 0.25, recall tăng từ 54.2% lên 62.7%, còn precision giảm từ 72.6% xuống 69.0%. Trong ô `r059.jpg` của ảnh batch, khung ở giữa vẫn bám người. Một phần xe sát mép bị cắt ở đường ghép. Em giữ mosaic làm ứng viên và quay lại `mix_100` để thử riêng bộ lọc ban ngày. [Batch mosaic](results/mix_100_mosaic_batch.jpg)
5. [mix_100_day](experiments/mix_100_day.json) chỉ lấy ảnh CARLA có `night=0` để thử giảm khác biệt về ánh sáng với ảnh thật. Từ 224 ảnh đủ điều kiện, lượt này lấy 100 ảnh bằng seed 0. So với `mix_100`, có 46 ảnh được giữ và 54 ảnh ban đêm được thay bằng ảnh ban ngày. AP50 là 50.8, thấp hơn 0.7 điểm. Nhóm ảnh mới cũng khác về bối cảnh và thời tiết, nên khó quy riêng mức giảm này cho ánh sáng. Sau lượt này, em chọn cấu hình theo AP50 trên ảnh thật.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 43.6 | 63.1 | 24.2 | 53.5 | 68.5 | 89.7 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 40.1 | 49.6 | 30.7 | 35.2 | 79.4 | 100.0 |
| mix_100_mosaic | 30+100+0 | 400 | 480 | 10 | 55.5 | 71.3 | 39.8 | 62.7 | 69.0 | 100.0 |
| mix_100 | 30+100+0 | 400 | 480 | 10 | 51.5 | 66.9 | 36.1 | 54.2 | 72.6 | 98.1 |
| mix_100_flip | 30+100+0 | 400 | 480 | 10 | 51.5 | 65.3 | 37.7 | 54.2 | 74.8 | 100.0 |
| mix_100_day | 30+100+0 | 400 | 480 | 10 | 50.8 | 64.0 | 37.5 | 52.8 | 70.8 | 100.0 |
| mix_200 | 30+200+0 | 400 | 480 | 10 | 48.5 | 68.5 | 28.5 | 54.2 | 74.8 | 100.0 |

Em chọn **mix_100_mosaic** vì đạt AP50 cao nhất. Lượt này dùng 30 ảnh thật, 100 ảnh CARLA và mosaic. Trên 24 ảnh đánh giá, AP50 tăng **11.9 điểm**, từ 43.6 của `real_only` lên **55.5**. Điểm `car` tăng 8.2 điểm lên 71.3, còn `person` tăng 15.6 điểm lên 39.8. [Cấu hình được chọn](experiments/mix_100_mosaic.json) · [Các lỗi bỏ sót còn lại](results/mix_100_mosaic_misses.jpg)

Em dùng cùng 24 ảnh để so nhiều lượt rồi chọn lượt đứng đầu, nên mức tăng có thể nhỏ hơn khi đổi sang tập ảnh khác. Tập đánh giá cũng chỉ có 30 khung `person`, nên vài trường hợp bỏ sót có thể ảnh hưởng rõ đến điểm của lớp này. Em cần một tập ảnh thật riêng để kiểm tra lại mức tăng.
