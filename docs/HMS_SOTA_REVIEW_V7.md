# Tham khảo giải pháp HMS cho v7 — 06/12/2026

> Khảo sát đầy đủ hơn ngày 21/12/2026: [phase dữ liệu/loss/biểu diễn/model/ensemble và đánh giá cuối](HMS_RESEARCH_ROADMAP.md). Bản mới xác minh thêm nội dung nguyên tác Sony từ search index, nguồn VIPEEGNet, foundation models và giới hạn benchmark các bài 2026. Tài liệu dưới đây là bối cảnh khi xây v7, không phải kết quả thí nghiệm nhóm.

Không có một con số “SOTA” so sánh trực tiếp được giữa leaderboard Kaggle, patient split tự tạo, tập lọc high-quality hoặc bài báo bỏ lớp. Bản này chọn kỹ thuật có thể kiểm chứng và vừa luồng năm backbone 2D; không tuyên bố đạt điểm của tác giả.

| Nguồn chính | Nội dung quan sát được | Quyết định v7 |
|---|---|---|
| [15th-place public solution](https://github.com/brendanartley/HMS-Competition) | Kết hợp Wavenet, STFT và spectrogram, timm backbones; nhiều cách augmentation và học ưu tiên nhãn nhiều phiếu | Tham khảo bối cảnh dài/ngắn, pretrained 2D và tính đa dạng mô hình. Không gọi 8-channel spectrogram của nhóm là tái lập multimodal hoặc attention pooling đó. Giữ mọi dòng trong full fit theo yêu cầu. |
| [4th-place public resources](https://github.com/bilzard/kaggle-hms-public) | GroupKFold theo bệnh nhân, nhiều fold/seed, kết hợp xác suất và xuất submission | Giữ patient validation và thêm ensemble checkpoint; không chạy 15 model/kiến trúc như công thức tài nguyên lớn của tác giả. |
| [HMS official overview/evaluation](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/overview/citation) | KL là metric; 7 cột submission, mỗi hàng tổng 1; code competition, Internet off và giới hạn 9 giờ | Tách training và offline inference. Không train trong version submit. |
| [timm model API](https://huggingface.co/docs/timm/reference/models) | Tạo model, in_chans, num_classes, pretrained config | Dùng adapter input 8 kênh, 6 logits; record version/tag; inference không tải weights. |
| [SpecAugment](https://arxiv.org/abs/1904.08779) | Mask thời gian/tần số trên biểu diễn phổ, nghiên cứu gốc về tiếng nói | Triển khai mask nhỏ để thử trên train, không suy ra đã có lợi trên HMS. |
| [Dual-Stream Contrastive Fusion with Attention-Mamba, 2026](https://www.frontiersin.org/journals/neurology/articles/10.3389/fneur.2026.1906078/abstract) | Bài báo nêu DINOv2/EEG-Transformer/fusion và kết quả trên 39.946 đoạn high-quality từ 1.063 bệnh nhân | Benchmark khác tập toàn bộ 106.800 đoạn; không lấy điểm bài báo làm mục tiêu tương đương, không gắn module/weights chưa tái lập vào năm backbone rồi gọi là SOTA. |

[Write-up đội Sony hạng nhất](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/writeups/team-sony-1st-place-solution-team-sony) được tìm thấy, nhưng công cụ không đọc được nội dung đầy đủ; không dùng một bản tóm tắt không xác minh để điền chi tiết công thức.

V7 là **pipeline tham khảo các giải pháp mạnh**, chưa phải hệ thống đã được chứng minh vượt baseline. Hybrid là lựa chọn thử nghiệm do nhóm yêu cầu, không phải thành phần được suy ra là tốt nhất từ các nguồn trên. So sánh recipe bằng cùng validation và chỉ chốt bằng development; giữ test ẩn cho Kaggle chấm.

Bản sửa theo yêu cầu chỉ khác backbone đặt USE_PRETRAINED=False cho mọi thành viên. ImageNet pretrained trong bảng tham khảo là hướng ablation riêng cho backbone hỗ trợ; không còn là mặc định của bảng chính. Không suy ra các model khởi tạo ngẫu nhiên sẽ đạt chất lượng tương đương giải pháp đoạt giải dùng pretrained/ensemble lớn.
