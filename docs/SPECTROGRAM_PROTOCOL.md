# Quy trình spectrogram và nhãn

**Hạn giao diện:** 27/11/2026. **Hạn dataloader chạy được:** 29/11/2026.  
**Ngày thực nghiệm độc lập:** 28/11/2026.  
**Trạng thái:** Dataset và DataLoader đã chạy trên Kaggle; chờ tích hợp fold chung, thống nhất chuẩn hóa/shape và kiểm thử CNN.

Theo [TEAM_PLAN.md](TEAM_PLAN.md), [MODEL_SELECTION.md](MODEL_SELECTION.md) và [REFERENCES.md](REFERENCES.md#tv3). Sử dụng spectrogram được Kaggle cung cấp, không tự tạo spectrogram từ EEG thô trong phiên bản này.

## 1. Kiểm tra dữ liệu thật

Nguồn dữ liệu: HMS - Harmful Brain Activity Classification trên Kaggle. Notebook thực nghiệm: [`03_spectrogram_dataset.ipynb`](../notebooks/03_spectrogram_dataset.ipynb).

| Mục | Quan sát và quyết định |
|---|---|
| Metadata | `train.csv` có 106.800 dòng và 15 cột; mỗi dòng là một đoạn có nhãn, không phải một bệnh nhân hay một file độc lập. |
| File spectrogram | 11.138 file Parquet trong `train_spectrograms/`. Một file có thể được dùng cho nhiều `label_id` với các offset khác nhau. |
| Cột và kênh | 401 cột: `time` và 400 bin tần số, gồm 100 bin cho mỗi vùng LL, RL, LP, RP. Sắp xếp tần số theo giá trị số tăng dần. |
| Trục thời gian | Các file khảo sát có mốc 1, 3, 5, ... giây, bước 2 giây. |
| Kích thước | File đầu tiên có shape `(300, 401)`. Năm file lấy mẫu bổ sung với seed 42 có lần lượt 302, 365, 486, 301, 336 hàng; tất cả có 401 cột. |
| Giá trị thiếu | File đầu có 10.400 NaN (8,67%), không có Inf hay giá trị âm. Một trong năm file bổ sung có 49,67% NaN; bốn file còn lại không có NaN. Đây là khảo sát trên mẫu, không phải thống kê chất lượng toàn bộ file. |
| Biên độ | File đầu có min 0, max 206.415,05; mean 55,12431 và std 1.962,71 trên các giá trị hữu hạn. Cần giảm ảnh hưởng của giá trị cực lớn. |
| Offset | 106.800 offset được thống kê (0 giá trị thiếu); khoảng quan sát 0–17.632 giây, trung vị 62 giây, 4.686 giá trị phân biệt; 982 dòng có offset không chia hết cho 2. |
| Cửa sổ | Đề xuất 600 giây, 300 bước thời gian; giữ vùng ngữ cảnh spectrogram tương ứng với nhãn. |
| Shape | Đề xuất `(4, 100, 300)` theo thứ tự channel, frequency, time; chờ TV2 thống nhất. |

### 1.1. Kiểm tra offset và cửa sổ

Đọc file bằng `spectrogram_id`, lấy `spectrogram_label_offset_seconds` của từng `label_id`. Với offset `o`, lấy các mốc `time` thuộc khoảng nửa mở `[o, o + 600)`. Mốc đầu kỳ vọng trên lưới đã quan sát là `1 + 2 * ceil((o - 1) / 2)`; các mốc sau cách nhau 2 giây. Căn chỉnh theo đúng mốc thời gian, không dồn dữ liệu về đầu khi một hàng bị thiếu.

| Trường hợp | Shape gốc | Shape sau cắt | Mốc thời gian | Kết quả |
|---|---|---|---|---|
| Cùng một file, offset 0 giây | (320, 401) | (300, 401) | 1–599 giây | PASS |
| Cùng một file, offset 40 giây | (320, 401) | (300, 401) | 41–639 giây | PASS |
| Một mẫu offset 675 giây | — | Tensor (4, 100, 300) | Kiểm thử offset lẻ | PASS |
| Bỏ mốc 101 giây (mô phỏng) | — | Tensor (4, 100, 300) | Padding đúng vị trí thứ 50 (chỉ số từ 0) | PASS |

`spectrogram_id` và `label_id` thực của các ví dụ được quan sát trong output Notebook riêng trên Kaggle; không đưa định danh mẫu hoặc bảng dữ liệu thô lên GitHub. Notebook vẽ ba hình: spectrogram gốc, cửa sổ offset 0 và cửa sổ offset 40 giây; mỗi hình có bốn vùng tín hiệu. Trục thời gian và tần số được giữ đúng đơn vị, sử dụng `log1p` để hiển thị và màu xám cho giá trị không hợp lệ.

## 2. Quy trình tiền xử lý

Mã sử dụng lại nằm ở [`src/hms_eeg/spectrogram_dataset.py`](../src/hms_eeg/spectrogram_dataset.py).

1. **Crop/padding:** lấy cửa sổ theo offset, sắp xếp theo `time`, kiểm tra trùng mốc và căn chỉnh theo lưới 300 bước. Các mốc thiếu được bổ sung NaN đúng vị trí.
2. **Tách kênh:** bỏ cột `time`, nhóm cột theo LL, RL, LP, RP, sắp xếp 100 bin tần số từng nhóm, chuyển vị thành `(frequency, time)` rồi stack thành `(4, 100, 300)`.
3. **Kiểm tra giá trị:** chỉ coi giá trị hữu hạn và không âm là hợp lệ; NaN, Inf, số âm và padding không tham gia tính thống kê.
4. **Log-transform:** áp dụng `log1p(x) = ln(1+x)` trên các giá trị hợp lệ.
5. **Clipping:** cắt phía trên tại phân vị 99,5% của giá trị sau log trong từng kênh của cửa sổ.
6. **Chuẩn hóa:** Z-score trên giá trị hợp lệ của từng kênh/cửa sổ, `z = (x - mean) / std`. Nếu `std <= 1e-6` hoặc không có giá trị hợp lệ, kênh trả toàn số 0. Các vị trí không hợp lệ được điền 0 sau chuẩn hóa.
7. **Đầu ra:** tensor `float32`, không còn NaN/Inf trong các mẫu kiểm tra; không dùng augmentation ở phiên bản này.

### Phạm vi và nguyên tắc chống rò rỉ

Phiên bản độc lập dùng **thống kê nội bộ từng cửa sổ**, không học hoặc lưu bộ tham số scale/clipping chung trên toàn bộ dataset. Đây là phương án tạm thời phục vụ kiểm thử kỹ thuật, **chưa phải phương án chuẩn hóa fit trên train đã chốt** theo kế hoạch nhóm. Việc chuẩn hóa riêng từng cửa sổ có thể làm mất thông tin biên độ tuyệt đối; điền 0 cũng không phân biệt được giá trị thiếu và giá trị trung tính nếu không có mask riêng. Cần đánh giá tác động khi tích hợp CNN.

Khi nhận fold từ TV1, thống nhất với TV2/TV4 cách scale và clipping cuối cùng. Nếu dùng tham số chuẩn hóa chung thì phải fit chỉ từ fold 2–4, lưu tham số và áp dụng nguyên trạng cho validation fold 1. Khi fit cuối trên fold 1–4, tính lại tham số từ phần fit đó. Không dùng fold 0 để chọn cấu hình, không lấy thống kê từ validation/test để fit tham số chung. Việc hiện thực hóa và kiểm thử bộ tham số train-only còn chờ tích hợp, không đánh dấu hoàn thành trong phiên bản này.

### Xử lý dữ liệu lỗi

- Offset âm, không hữu hạn hoặc cửa sổ rỗng: báo lỗi.
- Mốc thời gian trùng, không phù hợp lưới hoặc số bin mỗi vùng khác 100: báo lỗi, không âm thầm đổi dữ liệu.
- File Parquet không tồn tại: `FileNotFoundError`; lỗi đọc/xử lý được bọc `RuntimeError` kèm `label_id`, `spectrogram_id`, offset.
- ID thiếu/trùng, nhãn consensus không nhận diện được, phiếu âm/không hữu hạn hoặc tổng phiếu không dương: báo lỗi.
- Dataset không tự động bỏ dòng. Trong smoke test 16 mẫu, cả 16 mẫu được đọc thành công và không loại mẫu nào. Chưa audit số mẫu lỗi/loại hoặc số bệnh nhân theo từng fold; cần thống nhất quy tắc loại mẫu và lưu danh sách/số lượng trước khi train chính thức.

## 3. Nhãn và hàm loss

### 3.1. Thứ tự sáu lớp

Sử dụng helper gốc `normalized_votes`, `consensus_indices` trong [`targets.py`](../src/hms_eeg/targets.py) và `VOTE_COLUMNS` trong [`constants.py`](../src/hms_eeg/constants.py).

| Chỉ số | Ký hiệu | Cột phiếu | Nhãn consensus gốc |
|---:|---|---|---|
| 0 | SZ | `seizure_vote` | Seizure |
| 1 | LPD | `lpd_vote` | LPD |
| 2 | GPD | `gpd_vote` | GPD |
| 3 | LRDA | `lrda_vote` | LRDA |
| 4 | GRDA | `grda_vote` | GRDA |
| 5 | Other | `other_vote` | Other |

Soft label: `q_i = v_i / sum(v_j)` với sáu lớp, tổng mỗi hàng bằng 1. Hard label: chỉ số từ `expert_consensus`, không thay bằng argmax khi đồng phiếu. Đây là sáu mẫu hoạt động EEG, không phải sáu chẩn đoán bệnh đồng thời.

Kiểm tra metadata: 106.800 soft label có shape `(106800, 6)` và hard label `(106800,)`; số phiếu mỗi mẫu từ 1 đến 28; 5.248 mẫu có nhiều lớp đồng hạng phiếu cao nhất; không có consensus nằm ngoài các lớp có phiếu cao nhất. Trung bình xác suất lớn nhất của soft label là 0,8160. Điều này cho thấy phân bố phiếu chứa thêm thông tin về bất đồng giữa chuyên gia.

### 3.2. So sánh loss

| Hàm | Biểu thức mỗi mẫu | Vai trò |
|---|---|---|
| Hard Cross-Entropy | `-log(p_y)` | Đối chiếu theo nhãn consensus. |
| Soft Cross-Entropy | `-sum(q_i * log(p_i))` | Loss huấn luyện đề xuất; giữ phân bố phiếu. |
| KL Divergence | `sum(q_i * log(q_i/p_i))` | Metric đánh giá chính theo giao thức nhóm. |

Với `p = softmax(logits)` và `q` cố định, `Soft CE = KL(q || p) + H(q)`, do đó có cùng gradient theo logits nếu cùng cách lấy trung bình. Trong thực nghiệm dùng 8 nhãn thật chưa đồng thuận hoàn toàn và logits mô phỏng (seed 42): Hard CE = 1,893631; Soft CE = 2,069987; KL = 1,488735; entropy nhãn = 0,581253. Kiểm tra đồng nhất Soft CE/KL + entropy, gradient và backward đều PASS. Đây **không phải** kết quả chất lượng CNN hay điểm validation/test.

## 4. Hợp đồng Dataset/DataLoader

Mỗi phần tử của `SpectrogramDataset` trả dictionary theo bảng sau. Cấu hình mặc định `window_rows=300`, `batch_size=8`, `seed=42`, `num_workers=0`, `shuffle=False`.

| Key | Một mẫu | Một batch | Dtype |
|---|---|---|---|
| `inputs` | `(4, 100, 300)` | `(B, 4, 100, 300)` | `torch.float32` |
| `target_probs` | `(6,)` | `(B, 6)` | `torch.float32` |
| `consensus` | scalar | `(B,)` | `torch.int64` |
| `label_id` | scalar | `(B,)` | `torch.int64` |

`B` là số mẫu thực tế của batch, batch cuối có thể nhỏ hơn batch size. Kích thước thời gian được cấu hình bằng `window_rows`; số vùng và số bin hiện cố định. `label_id` dùng để ghép dữ liệu/dự đoán, không đưa vào CNN như một đặc trưng.

### 4.1. Cách khởi tạo độc lập trên Kaggle

Cài package từ thư mục repo (`python -m pip install -e .`) và dùng môi trường đã có PyTorch, pandas, NumPy, pyarrow. Nếu package chưa cài trên Kaggle, có thể thêm thư mục `src` của repo vào `sys.path`. Dataset cuộc thi phải được gắn hợp lệ vào Notebook. Không tải hoặc chia sẻ lại dữ liệu thô ngoài phạm vi cho phép.

```python
from pathlib import Path
import pandas as pd
from hms_eeg.spectrogram_dataset import SpectrogramDataset, make_dataloader

DATA_DIR = next(
    p.parent for p in Path('/kaggle/input').rglob('train.csv')
    if (p.parent / 'train_spectrograms').is_dir()
)
metadata = pd.read_csv(DATA_DIR / 'train.csv')
# Chỉ kiểm tra kỹ thuật trước khi có fold chung; không huấn luyện/đánh giá.
subset = metadata.drop_duplicates('spectrogram_id').head(8)
dataset = SpectrogramDataset(subset, DATA_DIR / 'train_spectrograms')
loader = make_dataloader(dataset, batch_size=8, shuffle=False, seed=42)
batch = next(iter(loader))
for key, value in batch.items():
    print(key, tuple(value.shape), value.dtype)
```

Đoạn ví dụ này minh họa API; kết quả thực nghiệm 16 mẫu ở mục 5 được lấy bằng quy tắc chọn mẫu khác trong Notebook.

### 4.2. Tích hợp fold chính thức (chưa chạy)

Khi có `train_folds.csv` của TV1, dùng cùng phiên bản với TV4/TV5. Ghép theo `label_id`, kiểm tra ID duy nhất, đủ metadata, bệnh nhân không giao nhau giữa các fold. Ví dụ chuẩn bị loader cho giai đoạn thử nghiệm (vẫn cần hoàn tất quyết định chuẩn hóa trước khi train):

```python
folds = pd.read_csv(FOLD_PATH)  # đường dẫn output chính thức từ TV1
assert metadata['label_id'].is_unique and folds['label_id'].is_unique
assert set(metadata['label_id']) == set(folds['label_id'])
assert folds[['label_id', 'patient_id', 'fold']].notna().all().all()
assert folds['fold'].isin([0, 1, 2, 3, 4]).all()
assert folds.groupby('patient_id')['fold'].nunique().eq(1).all()

merged = metadata.merge(
    folds[['label_id', 'patient_id', 'fold']],
    on=['label_id', 'patient_id'], how='left', validate='one_to_one'
)
assert merged['fold'].notna().all()
train_frame = merged[merged['fold'].isin([2, 3, 4])]
val_frame = merged[merged['fold'].eq(1)]
assert set(train_frame['patient_id']).isdisjoint(val_frame['patient_id'])

train_dataset = SpectrogramDataset(train_frame, DATA_DIR / 'train_spectrograms')
val_dataset = SpectrogramDataset(val_frame, DATA_DIR / 'train_spectrograms')
train_loader = make_dataloader(train_dataset, batch_size=8, shuffle=True, seed=42)
val_loader = make_dataloader(val_dataset, batch_size=8, shuffle=False, seed=42)
```

Không sử dụng fold 0 cho lựa chọn mô hình. Giai đoạn cuối fit lại fold 1–4 và chỉ đánh giá fold 0 sau khi khóa phương pháp. Số mẫu và bệnh nhân mỗi tập phải ghi theo file fold thật, không giả định tỷ lệ chính xác.

### 4.3. Định dạng dự đoán bàn giao

CNN phải trả logits `(B, 6)`; dùng softmax theo chiều lớp. File dự đoán nội bộ có header chính xác:

```csv
label_id,seizure_vote,lpd_vote,gpd_vote,lrda_vote,grda_vote,other_vote
```

Mỗi dòng ứng với một `label_id` duy nhất, sáu xác suất hữu hạn, không âm, không lớn hơn 1 và tổng bằng 1 (sai số số học cho phép). Không đổi tên cột xác suất thành ký hiệu hiển thị SZ/LPD/... . Notebook đã khai báo hàm `predictions_to_dataframe`; chưa chạy kiểm thử xuất CSV hoàn chỉnh, chưa có dự đoán CNN chính thức. Phần này tiếp tục khi tích hợp với TV2/TV4.

## 5. Smoke test và kết quả thực nghiệm

**Môi trường ghi nhận:** Kaggle CPU, PyTorch 2.11.0+cpu, Python 3.13.18, pytest 8.4.2; metadata Notebook ghi Docker image version ID 28755. Seed kiểm thử 42. Các phiên bản thư viện còn lại và link Save Version chính thức chưa được ghi nhận.

**Chọn mẫu:** hai dòng có offset đầu/cuối từ cùng một spectrogram, một dòng offset không chia hết cho 2, thêm 13 dòng từ các spectrogram khác nhau lấy mẫu với seed 42, loại ID trùng. Kết quả 16 ID duy nhất, 2 batch, batch size 8, `num_workers=0`, `shuffle=False`. Đây là smoke test độc lập trên dữ liệu gốc trước khi có fold, không train hoặc đánh giá mô hình; chưa xác minh các mẫu thuộc fold nào.

| Kiểm tra | Kết quả Kaggle ngày 28/11/2026 |
|---|---|
| Shape và dtype một mẫu/batch | PASS; inputs `(8, 4, 100, 300)`, targets `(8, 6)`, consensus và ID `(8,)`. |
| Tiền xử lý mẫu có 10.400 NaN | PASS; 0 NaN, 0 Inf, mean xấp xỉ 0, std 0,9556847. |
| Tiền xử lý offset lẻ và padding mô phỏng | PASS |
| Kết quả tiền xử lý module khớp Notebook | PASS |
| Duyệt cả hai batch, 16 mẫu thật | PASS; tensor hữu hạn, xác suất đúng miền và tổng bằng 1. |
| ID và nhãn khớp metadata | PASS; không trùng ID trong tập kiểm thử. |
| `test_crop` | PASSED |
| `test_odd_offset` | PASSED |
| `test_missing_values` | PASSED |
| `test_padding` | PASSED |
| `test_invalid_offset` | PASSED |
| `test_dataloader` | PASSED |
| Tổng pytest | 6 passed in 2.99s (dữ liệu tổng hợp tạo trong test). |
| Forward/loss/backward với CNN chính thức | Chưa chạy; kiểm thử gradient của loss trên logits mô phỏng đã PASS. |

File kiểm thử: [`tests/test_spectrogram_dataset.py`](../tests/test_spectrogram_dataset.py). Từ thư mục gốc repository, cài dependencies cần thiết và chạy:

```bash
python -m pip install -e ".[deep,dev]"
python -m pytest tests/test_spectrogram_dataset.py -v
```

Lệnh test dùng dữ liệu tổng hợp và Parquet tạm, không cần tải dữ liệu HMS. Việc chạy lại trên bản clone sau khi ghép file cần được người bàn giao xác nhận.

Notebook tạo các file minh chứng trong `/kaggle/working/outputs/`: `spectrogram_survey.csv`, ba hình `spectrogram_original.png`, `spectrogram_offset_0.png`, `spectrogram_offset_40.png`, `label_summary.csv`, `label_distribution.png`, `loss_comparison.csv`, `smoke_report.json`. Bản Notebook commit đã bỏ output chứa dữ liệu; giữ kết quả gốc trên Kaggle riêng tư, không commit Parquet, ID mẫu, dữ liệu thô hoặc checkpoint.

## 6. Nguồn tham khảo và phần sử dụng

Danh mục lấy từ [REFERENCES.md](REFERENCES.md#tv3) của nhóm. Không ghi nhận đã tái lập notebook ngoài hoặc sử dụng điểm leaderboard làm kết quả thực nghiệm.

| Nguồn | Phần liên quan | Phiên bản/trạng thái |
|---|---|---|
| R2 – [HMS Data](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/data) | Dataset và schema/offset được kiểm tra trực tiếp trên dữ liệu gắn vào Notebook. | Thực nghiệm 28/11/2026; dataset revision chưa ghi. |
| R7 – [How To Make Spectrogram from EEG, Chris Deotte](https://www.kaggle.com/code/cdeotte/how-to-make-spectrogram-from-eeg) | Tham khảo mở rộng về biểu diễn thời gian–tần số; không dùng mã tạo spectrogram mới. | Nguồn trong lộ trình; chưa ghi version hay xác nhận đọc toàn bộ. |
| R15 – [PyTorch Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html) | API Dataset, DataLoader và cách gom batch. | PyTorch thực chạy 2.11.0+cpu; revision tài liệu chưa ghi. |
| R17 – [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html), [KLDivLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html) | Nhãn cứng/mềm, log_softmax và reduction batchmean; đối chiếu bằng thực nghiệm gradient. | PyTorch thực chạy 2.11.0+cpu; revision tài liệu chưa ghi. |
| R6 – [EfficientNetB0 Starter, Chris Deotte](https://www.kaggle.com/code/cdeotte/efficientnetb0-starter-lb-0-43) | Nguồn đối chiếu luồng input → train → dự đoán khi thống nhất model. | Chưa dùng mã hay weights; chưa ghi version. |

## 7. Xác nhận bàn giao ngày 6

| Mục | Trạng thái tại thời điểm lập tài liệu |
|---|---|
| Protocol, quy tắc offset và tiền xử lý | Đã ghi phương án độc lập và các quyết định cần xác nhận. |
| Notebook khảo sát | `notebooks/03_spectrogram_dataset.ipynb`; kết quả chạy trên Kaggle ngày 28/11/2026; URL/version Save Version chưa ghi. |
| Loader và kiểm thử | `src/hms_eeg/spectrogram_dataset.py`, `tests/test_spectrogram_dataset.py`; commit chờ người bàn giao thực hiện. |
| Batch thật | 16 mẫu, 2 batch, 6/6 unit test; kết quả ghi ở mục 5. |
| File fold TV1 | Chưa nhận/xác nhận phiên bản. |
| Shape và chuẩn hóa chính thức | Chưa chốt với TV2/TV4; tham số train-only chưa triển khai. |
| Số mẫu/bệnh nhân và mẫu lỗi theo fold | Chưa kiểm tra; không loại mẫu trong smoke test 16 mẫu. |
| Kiểm tra định dạng dự đoán | Header và hàm đã chuẩn bị; kiểm thử CSV và dự đoán thật còn chờ. |
| Forward/loss/backward qua model TV2 | Chưa chạy. |
| TV4 kiểm tra và ngày xác nhận | Chưa xác nhận. |
| Hỗ trợ cache/tối ưu, checkpoint và inference | Thực hiện ở các mốc tiếp theo sau tích hợp. |

**Kết luận:** phần tiền xử lý, nhãn, Dataset/DataLoader và smoke test độc lập đã chạy thành công. Đây là bản bàn giao kỹ thuật ban đầu, chưa phải xác nhận hoàn thành toàn bộ giao thức train/validation/test hoặc tích hợp mô hình.
