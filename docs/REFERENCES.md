# Tài liệu, notebook và mã nguồn tham khảo

Danh mục phục vụ [kế hoạch 5 người](TEAM_PLAN.md), đối chiếu link/tên nguồn ngày **24/11/2026**. Đây là gợi ý đọc, chưa phải danh sách notebook nhóm đã chạy thành công. Một số trang Kaggle yêu cầu đăng nhập để xem code/input; khi dùng phải ghi phiên bản thực tế. Các bài giải hạng cao được ghi theo công bố của chính tác giả.

## Nguồn gốc và nền tảng khoa học thần kinh

| Mã | Nguồn | Dùng để làm gì | Người đọc |
|---|---|---|---|
| **R1** | [HMS Overview/Evaluation](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/overview) | Xác định tác vụ, sáu lớp, phiếu chuyên gia, yêu cầu xác suất và KL. | Tất cả |
| **R2** | [HMS Data](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/data) | Nguồn dữ liệu chính; đọc mô tả metadata, EEG/spectrogram và offset trước khi viết loader. | TV1/TV3/TV4 |
| **R3** | [Hirsch et al., ACNS Standardized Critical Care EEG Terminology, 2021 — PDF](https://www.acns.org/UserFiles/file/ACNSStandardizedCriticalCareEEGTerminology_rev2021.pdf) | Định nghĩa thuật ngữ seizure, periodic discharge và rhythmic delta activity; nguồn cho phần nền tảng và diễn giải hình. | TV1/TV2/TV5 |
| **R4** | [Jing et al., Development of Expert-Level Classification of Seizures and Rhythmic and Periodic Patterns During EEG Interpretation, 2023 — toàn văn](https://pmc.ncbi.nlm.nih.gov/articles/PMC10136013/) | Bối cảnh SPaRCNet, gán nhãn chuyên gia, thiết kế đánh giá theo bệnh nhân. Không coi dữ liệu/kết quả của bài báo là thực nghiệm của nhóm. | TV2/TV5 |

## Notebook HMS nên xem trước

Ưu tiên **R5–R7** cho phạm vi BTL. Hai notebook của Chris Deotte về EfficientNet và tạo spectrogram có nhiều lượt tham khảo trên Kaggle; giữ nguyên tên gốc có điểm LB để dễ tìm. Điểm trong tiêu đề không phải mục tiêu hay số liệu có thể so trực tiếp với test nội bộ.

| Mã | Notebook và tác giả | Phần nên xem | Đầu ra mong đợi của nhóm |
|---|---|---|---|
| **R5** | [HMS – Harmful Brain Activity Classification – EDA / Gunes Evitan](https://www.kaggle.com/code/gunesevitan/hms-harmful-brain-activity-classification-eda) | Cách khám phá dữ liệu và trình bày tín hiệu; đối chiếu với metadata thật. | TV1 tự tạo hình/audit từ phần dữ liệu của nhóm. |
| **R6** | [EfficientNetB0 Starter – [LB 0.43] / Chris Deotte](https://www.kaggle.com/code/cdeotte/efficientnetb0-starter-lb-0-43) | Các phần load dữ liệu, DataLoader, hiển thị batch, model, training và CV trong mục lục. | TV2 đề xuất model; TV3/TV4 xác định luồng input → train → dự đoán. |
| **R7** | [How To Make Spectrogram from EEG / Chris Deotte](https://www.kaggle.com/code/cdeotte/how-to-make-spectrogram-from-eeg) | Montage lưỡng cực và cách tạo spectrogram bằng Librosa. | TV3 giải thích biểu diễn thời gian–tần số; tự tạo phổ từ EEG chỉ làm khi còn thời gian. |
| **R8** | [WaveNet Starter – [LB 0.52] / Chris Deotte](https://www.kaggle.com/code/cdeotte/wavenet-starter-lb-0-52) | Hướng dùng raw EEG, để so sánh với CNN spectrogram. | TV2 có phương án tham chiếu trong bảng lựa chọn; không bắt buộc train thêm WaveNet. |

**Lưu ý R6:** tên vẫn là EfficientNetB0 nhưng phiên bản cập nhật có thể dùng backbone/inputs khác. Ghi version, framework, weights và dữ liệu phụ thuộc thực tế; không suy ra cấu hình chỉ từ tiêu đề. Notebook tham khảo có thể ghép thêm spectrogram tự tạo, còn hướng cơ bản của nhóm ưu tiên spectrogram cuộc thi cung cấp.

## Giải pháp hạng cao và GitHub để đọc thêm

| Mã | Nguồn tác giả công bố | Phần nên học | Mức ưu tiên |
|---|---|---|---|
| **R9** | [Team Sony – 1st place solution](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/discussion/492560) | Cách tóm tắt pipeline và validation; bài viết dẫn tới mã train/infer. | Đọc sau khi chốt CNN cơ bản |
| **R10** | [Team Sony – all train code](https://www.kaggle.com/code/sugupoko/1st-place-all-train-code) | Đối chiếu tổ chức thí nghiệm khi cần nghiên cứu sâu hơn. | TV2/TV4, tùy chọn |
| **R11** | [Team Sony – inference code](https://www.kaggle.com/code/sugupoko/1st-place-hms-inference-code) | Phân biệt phần training và phần chạy dự đoán. | TV4, tùy chọn |
| **R12** | [brendanartley/HMS-Competition — 15th place solution](https://github.com/brendanartley/HMS-Competition) | Cấu trúc `train.py`, `src/`, README và hướng multimodal trong mô tả của tác giả. | TV2/TV4; tham khảo tổ chức, không bắt buộc tái tạo |
| **R13** | [Anany-Garg/HMS---Harmful-Brain-Activity-Classification](https://github.com/Anany-Garg/HMS---Harmful-Brain-Activity-Classification) | Các notebook riêng cho spectrogram, EfficientNet, WaveNet, CatBoost và inference. Tác giả công bố đây là giải bronze. | Xem ví dụ chia notebook; ensemble là mở rộng |

Các giải này có phạm vi và ngân sách khác BTL. Không đưa ensemble, nhiều giai đoạn train hoặc lọc theo số phiếu thành yêu cầu bắt buộc. Nếu thử một ý tưởng, chỉ đánh giá trên validation của nhóm và ghi thay đổi trong log.

## Tài liệu triển khai và đánh giá chính thức

| Mã | Tài liệu | Áp dụng trong repo |
|---|---|---|
| **R14** | [scikit-learn StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) | TV1 dùng `scripts/make_folds.py`, nhóm theo `patient_id`; kiểm tra phân bố thực tế từng fold. |
| **R15** | [PyTorch Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html) | TV3 viết dataset và loader; trả kèm `label_id` để TV5 đối chiếu. |
| **R16** | [Torchvision EfficientNet-B0](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html) | TV2 kiểm tra API/weights nếu chọn backbone này; ghi phiên bản torchvision thực dùng. |
| **R17** | [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) và [KLDivLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html) | TV3/TV4 đối chiếu nhãn xác suất và loss; nếu dùng KLDivLoss cần hiểu input log-probability và reduction. KL báo cáo dùng helper thống nhất trong repo. |
| **R18** | [PyTorch Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html) | TV4 lưu/load checkpoint; TV3 thử infer lại trên phiên làm việc mới. |
| **R19** | [classification_report](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html) và [ConfusionMatrixDisplay](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ConfusionMatrixDisplay.html) | TV5 xuất metric từng lớp và confusion matrix; ghi thứ tự lớp, support và cách chuẩn hóa. |

## Lộ trình cho từng thành viên

<a id="tv1"></a>

### TV1

R1 → R2 → R5 → R14, sau đó R3 khi viết nền tảng. Kết quả đọc phải đi vào `data_audit.md`, file fold, hình EDA, notebook baseline và phần Dữ liệu/Baseline. Chạy script có sẵn trước khi viết lại chức năng tương tự.

<a id="tv2"></a>

### TV2

R1 → R6 → R8 → R4/R3; R9/R12 để mở rộng. Điền `MODEL_SELECTION.md` bằng bảng so sánh 1D CNN tham chiếu, CNN 2D nhỏ và EfficientNet; chốt một kiến trúc và tạo model chạy forward. Nếu chọn EfficientNet thì đối chiếu R16.

<a id="tv3"></a>

### TV3

R2 → R7 → R15 → R17, đối chiếu phần input của R6. Điền `SPECTROGRAM_PROTOCOL.md` với offset/shape/preprocessing thực tế; giao loader và batch thật cho TV4. Không mặc định spectrogram tự tạo có cùng cửa sổ và độ phân giải với spectrogram Kaggle.

<a id="tv4"></a>

### TV4

R6 → R17 → R18; R12 để tham khảo cấu trúc mã, R10/R11 chỉ khi cần. Giao mã train/infer, config, log và file dự đoán; thay split của notebook bằng file fold chung của nhóm.

<a id="tv5"></a>

### TV5

R1 → R19 → R3/R4, đọc thêm R9 để tham khảo cách kể lại một thực nghiệm. Ghép dự đoán theo `label_id`, tính metric bằng helper repo, đối chiếu cùng mẫu; kết luận thần kinh dùng bài báo/thuật ngữ thay vì notebook.

## Cách dùng và ghi nguồn trong bài

1. Mở nguồn gốc, lưu URL, tác giả, notebook version hoặc Git commit, ngày truy cập, framework và input cần gắn.
2. Ghi phần đã học/chỉnh: preprocessing, kiến trúc, loss hay vòng train. Khi dùng lại mã, giữ attribution và tuân thủ giấy phép của nguồn.
3. Dùng fold chung của nhóm; không sao chép điểm leaderboard vào bảng kết quả BTL. Thực nghiệm nào chưa chạy thì ghi rõ là đề xuất.
4. Với mỗi nguồn model, tóm tắt đầu vào → kiến trúc → nhãn/loss → split/metric → giới hạn. Với notebook, kiểm tra có train thật hay chỉ load weights/infer trước khi dùng nó làm mẫu huấn luyện.
5. Không khẳng định đã tái lập giải hạng cao nếu chỉ học ý tưởng hoặc chạy một phần.

## Bài mẫu của môn

- [Repo NeuroScience](https://github.com/duon9/NeuroScience): tham khảo cấu trúc repo/README của bài MRI/phình mạch.
- [Slide nhóm trước trên Canva](https://www.canva.com/design/DAG7BgCUyZg/lBxC6k1A060ilNi-ULv3_A/edit): tham khảo mạch thuyết trình, không sao chép hình/kết quả thành của nhóm mình.
- [Tệp Drive do nhóm cung cấp](https://drive.google.com/file/d/1NO_Awg1FGtZoo0juP8NIumd3hjhBt38v/view): giữ link để nhóm đối chiếu khi có quyền xem; nội dung tệp này chưa được kiểm chứng trong lần cập nhật danh mục.
