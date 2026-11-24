# Khung báo cáo và slide

Tham khảo nhịp trình bày của [slide bài mẫu](https://www.canva.com/design/DAG7BgCUyZg/lBxC6k1A060ilNi-ULv3_A/edit) và cách tổ chức repo [NeuroScience](https://github.com/duon9/NeuroScience), nhưng thay toàn bộ nội dung MRI/phình mạch bằng EEG và sáu mẫu hoạt động điện não của HMS.

## Báo cáo đề xuất (10–15 trang nội dung)

### Ai viết phần nào?

| Người | Nội dung phải giao TV5 | Bằng chứng kèm theo |
|---|---|---|
| TV1 | Dữ liệu, EDA, PSD/band power và baseline | Audit/fold, hình có chú thích, metric và dự đoán baseline |
| TV2 | Nghiên cứu liên quan, lý do chọn CNN, sơ đồ mạng | Bảng model, số tham số, link nguồn và phần tự triển khai |
| TV3 | Cửa sổ/offset, preprocessing, nhãn phân bố và dataloader | Protocol, shape, hình mẫu và kết quả kiểm tra batch |
| TV4 | Thiết lập huấn luyện, cấu hình, thời gian/tài nguyên, chạy lại | Log, config/epoch đã khóa, checkpoint/output và learning curve |
| TV5 | Bảng so sánh, metric, phân tích lỗi/đồng thuận và tổng hợp | CSV đánh giá chung, hình/bảng cuối, nguồn và bảng đóng góp |

Mỗi người giao bản nháp trước ngày 13. TV5 ghép và chỉnh mạch trình bày, cả nhóm rà số liệu/ngữ nghĩa trước ngày 15. Checklist chi tiết ở [TEAM_PLAN.md](TEAM_PLAN.md), nguồn nên đọc ở [REFERENCES.md](REFERENCES.md).

### Thứ tự nội dung

1. **Tóm tắt và đóng góp:** câu hỏi, dữ liệu, phương pháp, kết quả chính, giới hạn.
2. **Bối cảnh khoa học thần kinh:** điện não đồ đo gì; cơn động kinh, PD/RDA; ý nghĩa của SZ/LPD/GPD/LRDA/GRDA/Other và thuật ngữ ACNS.
3. **Dữ liệu và nhãn:** bệnh nhân/EEG/đoạn, ví dụ 50 giây và vùng gán nhãn, phân bố phiếu, rủi ro bất đồng chuyên gia.
4. **Phương pháp:** quy trình xử lý, chia theo bệnh nhân, đặc trưng PSD, mô hình baseline, CNN, loss, metric.
5. **Thực nghiệm và kết quả:** môi trường/seed/fold, bảng kết quả, đường học, confusion matrix, phân tích lỗi và ablation nhãn.
6. **Thảo luận:** mô hình học được gì, nhầm lẫn giữa mẫu nào, giới hạn dữ liệu ICU, chi phí tính toán, hướng mở rộng.
7. **Kết luận, phân công đóng góp, tài liệu tham khảo.**

## Slide đề xuất (10–12 slide)

1. Tên đề tài và nhóm.
2. Vấn đề: vì sao đọc EEG dài và khó.
3. Sáu mẫu EEG, ví dụ trực quan.
4. Dữ liệu HMS và phiếu chuyên gia.
5. Quy trình train/validation/test theo bệnh nhân.
6. Baseline phổ tần.
7. CNN spectrogram và loss.
8. Bảng so sánh kết quả.
9. Confusion matrix và 2 ví dụ nhầm.
10. Bất đồng chuyên gia và độ bất định.
11. Giới hạn và kết luận.
12. Đóng góp từng thành viên, nguồn chính.

Không sao chép ảnh/slides bài mẫu vào bài nộp. Mỗi hình kết quả cần có nguồn dữ liệu, chú thích, mẫu số và ghi rõ train/validation/test.
