# Bối cảnh khoa học thần kinh: sáu mẫu EEG của HMS

HMS yêu cầu dự đoán **mẫu hoạt động trên EEG** được chuyên gia quan sát ở bệnh nhân nặng. Sáu đầu ra là các nhóm mẫu loại trừ nhau trong bài toán, còn sáu cột `*_vote` ghi số phiếu chuyên gia cho từng mẫu. Đây không phải bài toán chẩn đoán nhiều bệnh đồng mắc. [HMS Overview](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/overview/citation)

| Ký hiệu | Tên tiếng Anh | Cách diễn đạt cho báo cáo |
|---|---|---|
| SZ | Seizure | Mẫu cơn động kinh trên EEG |
| LPD | Lateralized periodic discharges | Phóng điện định kỳ thiên về một bên |
| GPD | Generalized periodic discharges | Phóng điện định kỳ lan tỏa |
| LRDA | Lateralized rhythmic delta activity | Hoạt động delta có nhịp thiên về một bên |
| GRDA | Generalized rhythmic delta activity | Hoạt động delta có nhịp lan tỏa |
| Other | Other | Mẫu không thuộc năm nhóm trên trong tác vụ này |

Thuật ngữ PD/RDA, lateralized/generalized và tiêu chí nhận diện chi tiết cần đối chiếu [ACNS 2021](https://www.acns.org/UserFiles/file/ACNSStandardizedCriticalCareEEGTerminology_rev2021.pdf). Những đoạn có phiếu chia giữa các nhóm cho thấy các chuyên gia có thể không đồng thuận; vì vậy mô hình xuất phân bố xác suất và metric chính là KL divergence.

## Phần nhóm cần bổ sung từ dữ liệu thật

1. Hai đến ba ví dụ EEG/spectrogram có đủ `eeg_id`, offset, số phiếu, cách chọn kênh và chú thích trục.
2. Hình phổ tần cho ít nhất hai mẫu, giải thích quan sát trực tiếp, không suy luận nguyên nhân bệnh nếu dữ liệu không đủ.
3. Một trường hợp chuyên gia đồng thuận và một trường hợp bất đồng, kèm nhận xét vì sao mô hình có thể nhầm.
4. Trích dẫn điều khoản ACNS hoặc bài báo chuyên ngành cho các khẳng định y khoa cụ thể.
