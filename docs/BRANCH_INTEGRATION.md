# Tổng hợp các nhánh vào main

## Cập nhật tên nhánh theo yêu cầu ngày 30 tháng 11 năm 2026

Tên nhánh cá nhân đúng là **`kmt`**, thay cho `kmnt`. Checkout TV1 ở ổ D được đổi tên nhánh nhưng giữ nguyên
mọi thay đổi chưa commit. Bộ chuẩn bị dữ liệu thật, split v3, notebook và hướng dẫn Kaggle được tích hợp
trên `kmt` remote rồi merge vào `main`. Tên remote `kmnt` chỉ bị xóa sau khi kiểm tra lịch sử đã có trên `kmt`/`main`;
không xóa commit hoặc thay đổi dở dang của TV1.

Phần dưới ghi trạng thái trước các đợt tích hợp.

Kiểm tra remote ngày 30/11/2026 bằng `git fetch origin --prune` và lịch sử Git.

| Nhánh remote trước tích hợp | Commit | Nội dung / cách xử lý |
|---|---|---|
| `main` | `b618e95` | Scaffold, baseline EEG, tài liệu và phân công ban đầu |
| `kmnt` | `b618e95` | Cùng tip với main, đã có toàn bộ nội dung trên main |
| `nvn` | `b618e95` | Cùng tip với main, đã có toàn bộ nội dung trên main |
| `spectrogram-dataloader` | `afb7e2d` | Một commit thêm notebook TV3, module dataset, test và protocol; merge giữ lịch sử |

Tích hợp trên nhánh `codex/hms-shared-protocol` từ `origin/main`, merge `spectrogram-dataloader` bằng merge commit. Sau kiểm thử, cập nhật `origin/main` bằng push thông thường, không force, không xóa nhánh thành viên.

Checkout `D:/Workspace/harmful-brain-activity-classification` trên nhánh `kmnt` có thay đổi TV1 chưa commit từ chat trước. Chúng không phải nội dung branch remote, chưa nằm trong main và được giữ nguyên tại checkout đó. Đợt này không tự commit các thay đổi dở dang đó. Notebook chung mới đứng riêng và không phụ thuộc các file TV1 chưa commit.

Phần bổ sung chung: notebook tự chứa mã, mapping/manifest dùng chung, KL loss, train/final/test API, kiểm tra biên và bản đối chiếu báo cáo. Nội dung `03_spectrogram_dataset.ipynb` từ branch thành viên vẫn được giữ, còn `00_shared_hms_pipeline.ipynb` là điểm bắt đầu cho yêu cầu năm model mới.
