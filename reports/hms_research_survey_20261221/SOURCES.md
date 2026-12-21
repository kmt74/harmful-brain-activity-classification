# Nguồn khảo sát và mức kiểm chứng — 21/12/2026

Các liên kết dưới đây là nguồn của tác giả/ban tổ chức, repository chính thức hoặc bài nghiên cứu. Điểm nguồn chỉ là bối cảnh; không phải kết quả nhóm. “Code có liên kết” không đồng nghĩa đã tải dependency, train hoặc tái lập đúng score. Trang Kaggle/Nature có lúc không trả full text; khi đó dùng phần nội dung nguyên tác được search index hiển thị và ghi hạn chế.

| ID | Nguồn chính | Phần xác minh được và giới hạn |
|---|---|---|
| S01 | [HMS official](https://www.kaggle.com/c/hms-harmful-brain-activity-classification) | Mục tiêu harmful activity, KL, cuộc thi đóng 08/04/2024, hiển thị Late Submission. Chưa xác minh quyền/score cho tài khoản nhóm. |
| S02 | [Sony hạng 1](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/discussion/492560) | Index nguyên writeup có waveform đa tỷ lệ/CWT và nhãn theo eeg_id; công thức split/high-vote khác nhóm. Không dùng điểm CV đó như mục tiêu trực tiếp. |
| S03 | [Sony train](https://www.kaggle.com/code/sugupoko/1st-place-all-train-code/notebook), [inference](https://www.kaggle.com/code/sugupoko/1st-place-hms-inference-code) | Liên kết do tác giả cung cấp; chưa chạy. Tách một nhánh vừa sức, không gọi tái lập toàn bộ đội. |
| S04 | [NVIDIA/DD hạng 3](https://github.com/darraghdog/kaggle-hms-3rd-place-solution) | Repo xác nhận CNN phổ + CNN/Squeezeformer, dữ liệu lọc/4 folds và yêu cầu phần cứng gốc. Không dùng weights đã học HMS cho validation nhóm. |
| S05 | [Hạng 4 writeup](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/writeups/aillis-go-bilzard-4th-place-solution) | Index nguyên tác có raw channel-mixer, chất lượng kênh, curriculum và ensemble. Không làm theo thói quen overfit blend/LB của cuộc thi cho báo cáo khoa học. |
| S06 | [bilzard public code](https://github.com/bilzard/kaggle-hms-public) | Chỉ một phần giải pháp đội; seed/fold ensemble và preprocessing có thể dùng tham khảo. Điểm partial repo không đại diện toàn đội. |
| S07 | [Hạng 15](https://github.com/brendanartley/HMS-Competition) | WaveNet, STFT và nhánh phổ với attention pooling; repo đọc được. Thiết kế sampling/high-vote của tác giả cần ablation riêng. |
| S08 | [VIPEEGNet paper](https://www.nature.com/articles/s41746-025-02154-4), [Kaggle code](https://www.kaggle.com/code/sunyuri/hms-vipeegnet) | Bài dẫn notebook chính thức; cần kiểm đủ train/checkpoint khi triển khai. Trong kế hoạch không lấy public/private score giấy làm điểm tái lập; các bản index public score có thể không thống nhất. |
| S09 | [CBraMod official](https://github.com/wjq-learning/CBraMod), [paper](https://arxiv.org/abs/2412.07236) | Code/checkpoint được công bố. Là hướng transfer EEG tổng quát, chưa có score HMS sáu lớp chung protocol nhóm trong các nguồn đã kiểm. |
| S10 | [REVE project](https://brain.bzh/reve/), [code](https://github.com/elouayas/reve_eeg), [weights](https://huggingface.co/brain-bzh/reve-base) | Có code downstream và model card. Code MIT và điều khoản weights không giống nhau; khi bàn giao weights cần giữ provenance/license. Chưa kết luận không overlap HMS chỉ bằng tìm chữ trong card. |
| S11 | [LaBraM](https://github.com/935963004/LaBraM) | Có fine-tune/checkpoint, yêu cầu channel order và preprocessing riêng. Gợi ý dùng pretrained, không pretrain từ đầu. |
| S12 | [EEGPT BINE022](https://github.com/BINE022/EEGPT) | Đúng công trình universal/reliable representation NeurIPS 2024; có checkpoint và ví dụ linear-probe/fine-tune. Tên EEGPT còn được bài khác sử dụng, không lẫn citation. |
| S13 | [Attention-Mamba 2026](https://www.frontiersin.org/journals/neurology/articles/10.3389/fneur.2026.1906078/abstract) | Abstract chính thức có sáu lớp, DINOv2/EEG/contrastive, tập high-quality riêng. Chỉ dùng làm ứng viên và bối cảnh, không xem KLD paper là score Kaggle. Code tái lập chính thức chưa xác minh. |
| S14 | [KEEG-CL 2026](https://www.frontiersin.org/journals/neuroinformatics/articles/10.3389/fninf.2026.1971044/full) | Bài 11/12/2026 dùng task năm lớp; LVLM tạo feature offline. Không phù hợp để nộp hidden-test với API online; link repo được bài dẫn chưa truy cập đọc được. Không ưu tiên triển khai trước raw/spec baseline. |
| S15 | [TFCANet 2026](https://www.nature.com/articles/s41598-026-41636-7) | Bài loại Other, nên không xếp accuracy cạnh HMS sáu lớp. Khảo sát dùng điều kiện dataset, không lấy số score để chọn model. |
| S16 | [EEG-FM-Compass](https://arxiv.org/abs/2601.17883) | Bản v3 03/08/2026: so nhiều EEG FMs/specialists và chỉ ra giới hạn probe/scale. Không có bảo đảm model lớn hơn sẽ tốt hơn trên HMS. |
| S17 | [Reduced-montage & conformal preprint](https://www.medrxiv.org/content/10.64898/2026.12.01.26369358v1.full) | Preprint, chưa peer review; gợi ý phân tích montage/uncertainty. Chưa đưa vào nhánh ưu tiên; bảo đảm conformal cần điều kiện calibration/group/exchangeability riêng. |
| S18 | [DINOv2 official](https://github.com/facebookresearch/dinov2) | Có vision pretrained weights/code; adapter phổ RGB/8-channel là quyết định cần kiểm, không có thành tích HMS tự động. |

## Những gì không dùng để khẳng định SOTA

- [Writeup hạng 2](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/writeups/holiday-2nd-place-solution) được tìm thấy nhưng không đọc được nội dung chi tiết từ nguồn chính trong lần khảo sát này. Không điền công thức X3D/3D-CNN theo bản tóm tắt bên thứ ba rồi coi là đã xác minh.
- Không dựa vào trang tổng hợp giải pháp có thông tin lẫn sang BirdCLEF hoặc nhầm đội/thứ hạng.
- Không gắn các điểm 96–99% accuracy của task đã lọc/ít lớp vào bảng KLD test ẩn.
- Không coi code/model card là bằng chứng đã chạy tương thích Kaggle. Cần pilot forward/backward/checkpoint ở môi trường đích trước train dài.

## Nguồn nội bộ và mẫu trình bày

- [Protocol v7](../../docs/COMPETITION_V7.md), [notebook nguồn](../../scripts/build_competition_notebooks.py), [evaluation hiện có](../../src/hms_eeg/evaluation.py): kiểm cấu hình/đầu ra đang có, chưa suy ra đã có kết quả v7 thật.
- [Mapping/design đã khóa](../../artifacts/hms_competition_v7/design.json): số dòng/bệnh nhân và checksum.
- PDF gốc: C:/Users/minht/Downloads/Nhận diện phình mạch máu não bằng học sâu.pdf. Đã đọc 18 trang và xem hình trong lượt trước; dùng cách chia phần và bảng ablation làm mẫu trình bày, không chuyển nhiệm vụ phân đoạn sang HMS.

Ngày truy cập theo thời gian người dùng trong Codex: 21/12/2026 (Asia/Bangkok). Không có phép chạy model mới trong khảo sát này.
