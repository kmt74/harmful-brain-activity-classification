# Kiểm tra bản phát hành đợt 2

- 61 test đạt, 1 test có neural training được loại khỏi lệnh kiểm tra.
- 8 notebook mới, 67 cell/file, file lớn nhất khoảng624 KB; cả JSON UTF-8, JSON escape ASCII, toàn cell source và code source đều dưới900.000 bytes.
- Cùng runtime SHA và payload split development trong mọi notebook. Notebook 01–06 và alias đợt1 không thay đổi.
- Đã chạy toàn cell của 8 notebook bằng MODE=check trên dữ liệu thật, chặn nn.Module/AdamW initialization. Không dựng backbone hay train model.
- Đã kiểm inventory đủ 17.089 EEG / 11.138 spectrogram, đọc 12 mẫu đủ train/val × 6 lớp cho mỗi notebook, kiểm input/offset/target/finite.
- Metadata EDA dùng đủ 106.800 dòng / 1.950 bệnh nhân. Raw quality lấy mẫu 200 cửa sổ, seed 42; không tuyên bố audit chất lượng toàn bộ.
- Mapping CV 5 outer / 10 inner được freeze bằng metadata, nhúng theo bệnh nhân và kiểm checksum tái tạo từng dòng; mọi outer và inner val đều đủ 6 lớp, patient overlap = 0.
- Test dùng software fixtures cho luồng inner-selection→fresh-outer-fit→OOF, ghép xác suất theo ID, paired CI/ensemble, và inference test 3 EEG IDs không đọc nhãn train. Tensor-only forward geometry kiểm reshape/pooling bằng adapter giả; không thay thế kiểm real backbone.

**Chưa xác minh:** tải ImageNet weights, thực thi forward các backbone thật trên GPU Kaggle, thời gian/VRAM toàn bộ training và điểm model/submission. Có MODE=check và hướng dẫn pilot 1 epoch trước chạy dài. Không có số liệu model mới trong bản phát hành.

## Tái lập kiểm tra

```text
python scripts/build_phase2_notebooks.py
python scripts/check_phase2_notebooks.py --data-root <HMS_ROOT> --samples 12
python scripts/audit_phase2_release.py --data-root <HMS_ROOT> --output runs/phase2_eda --raw-samples 200
```

Các kiểm tra pytest dùng source src hiện tại (không để editable installation từ checkout cũ ghi đè): test_phase2, test_notebook_release, test_competition_v7, test_hybrid_loss, test_shared_protocol, test_protocol_v6, test_split_design_v5, test_spectrogram_dataset; bỏ test_train_and_final_test_boundary. Matplotlib backend Agg cho môi trường không có GUI.

Evidence: [verification.json](verification.json), [data-only notebook checks](data_only_notebook_checks.json), [notebook manifest](notebook_manifest.json), [inventory/EDA và CV audit](data_audit/verification.json). Hash file notebook là bytes bản release LF; Git attributes giữ LF cho notebook và mapping CSV.
