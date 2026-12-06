> **V7 là bản hiện hành.** Các file `*_v6_hybrid.ipynb` giữ nguyên notebook trước khi đổi sang train toàn bộ. V7 có input/recipe/stage khác, không resume chéo checkpoint. Xem [giao thức v7](../../docs/COMPETITION_V7.md).

> **Ablation KL trên cùng split 90/5/5:** các file `*_v6_kl.ipynb` giữ bản KL thuần, mapping giống v6-hybrid nhưng khác protocol/loss/run directory. Không resume chéo. Chúng cho phép thử KL vs hybrid công bằng, chưa có kết quả so sánh sẵn.

# Notebook lịch sử v3/v4/v5

Bản hiện hành là v6 90/5/5. Hai bản v5 giữ nguyên byte từ commit ff640f5; dùng để đọc/resume run v5 cũ. Không dùng checkpoint cũ đánh giá test nội bộ v6. Inference Kaggle có thể dùng preprocessing tương thích nhưng phải ghi đúng phiên bản model.

# Notebook v3/v4 lưu để tái lập lần chạy cũ

Hai bản v3 giữ nguyên từ commit 5acd0a1; hai bản v4 giữ nguyên từ commit 0298786. Dùng đúng phiên bản notebook tương ứng với checkpoint. Bản hiện hành dùng v5; v5 phải train mới vì bệnh nhân test thay đổi. Không trộn kết quả giữa các split. Notebook inference hiện hành có thể nạp model Small CNN v3/v4/v5 cho Kaggle nếu preprocessing tương thích.

# Notebook v3 lưu để tái lập lần chạy cũ

Hai notebook ở đây được giữ nguyên từ commit `5acd0a1`. Chúng tự chứa source/protocol/mapping v3, có thể đọc/resume checkpoint v3. SHA mapping v3: `e07d3d907e5780b82e65096f855a94a9573b9aa2d6e9a6e56bce8a37ddf10fd5`.

V3 có hạn chế test GPD tập trung vào ba bệnh nhân, nên bảng thí nghiệm chính chuyển sang v4. Giữ toàn bộ kết quả v3 làm lịch sử; không trộn với metric v4. Checkpoint v3 đã học một phần bệnh nhân test v4, vì vậy không dùng nó để đánh giá nội bộ v4.

Notebook `02_tien_kaggle_inference.ipynb` hiện hành có thể nạp trọng số v3 để nộp Kaggle; điểm nhận được phải ghi rõ model/split v3. Đây là nhiệm vụ inference riêng, không làm cho checkpoint v3 hợp lệ trên test nội bộ v4.
