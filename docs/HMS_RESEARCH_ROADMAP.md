# Khảo sát hướng mạnh cho HMS và lộ trình thí nghiệm theo phase

**Phạm vi đã chốt sau khảo sát:** [đợt 2 — một loss KL, bốn cấu hình, EDA, tổng hợp và patient CV](PHASE2_EXECUTION_PLAN.md). Bộ notebook 00_phase2/07–13 đã được sinh; cần chạy Kaggle để có kết quả model. Danh sách nhiều loss/hướng bên dưới là khảo sát, không phải danh sách bắt buộc chạy.

Cập nhật nguồn: **21/12/2026, Asia/Bangkok**. Đây là **khảo sát và kế hoạch nghiên cứu**, chưa phải kết quả train mới. Notebook v7 và mapping đang dùng được giữ nguyên; các phase nâng cao phải triển khai và kiểm tra riêng trước khi chạy. Không có phương pháp nào trong tài liệu được hứa sẽ thắng baseline trên phép chia của nhóm.

**Khuyến nghị:** giữ năm backbone làm đối chứng; ưu tiên EEG-to-image/VIPEEGNet, biểu diễn CWT, CNN–Squeezeformer và fusion EEG–spectrogram. Thử CBraMod rồi REVE như nhánh transfer learning mới. Chỉ thêm attention/Mamba/contrastive khi đã có đối chứng hai nhánh đơn giản. Đánh giá chính bằng **KL trên sáu lớp, ngoài bệnh nhân đã dùng để fit**, đồng thời báo cáo sai số từng lớp, calibration và chi phí.

## 1. Mục tiêu nghiên cứu và cấu trúc như bài thuyết trình mẫu

Mẫu PDF trong Downloads có 18 trang: vấn đề/mục tiêu, dữ liệu, sơ đồ toàn hệ thống, vai trò từng bước, nhiều loss và bảng bỏ từng thành phần ở trang 16. Ta học cấu trúc lập luận đó. HMS là dự đoán phân bố phiếu cho Seizure, LPD, GPD, LRDA, GRDA, Other; không có ground-truth mask mạch máu để dùng Dice/Tversky/nnU-Net như cùng một nhiệm vụ.

Năm câu hỏi cần trả lời bằng số liệu của nhóm:

1. Dữ liệu và số phiếu chuyên gia ảnh hưởng ra sao tới học và đánh giá?
2. Kaggle spectrogram, phổ tự tạo và EEG thô mang thông tin bổ sung nào?
3. KL thuần hay hybrid hiện tại phù hợp hơn với xác suất phiếu?
4. Kiến trúc chuyên cho tín hiệu, pretrained vision và EEG foundation model có cải thiện khả năng khái quát hóa không?
5. Fusion/ensemble có cải thiện đủ lớn so với độ dao động và chi phí tăng thêm không?

Sơ đồ thực nghiệm:

```mermaid
flowchart TD
    A[Phase 0: mục tiêu, dữ liệu và protocol] --> B[Phase 1: audit, montage, offset, chất lượng nhãn]
    B --> C[Phase 2: nhãn mềm và loss đối chứng]
    C --> D[Phase 3: Kaggle spec / STFT / CWT / EEG thô]
    D --> E[Phase 4: model đơn và pretrained]
    E --> F[Phase 5: fusion, contrastive, curriculum]
    F --> G[Phase 6: CV theo bệnh nhân và kiểm độ ổn định]
    G --> H[Phase 7: calibration, ensemble, phân tích lỗi]
    H --> I[Phase 8: full fit, offline submission, báo cáo]
```

Các phase là cách tổ chức nghiên cứu, không phải một chuỗi tám model phải chạy liên tiếp. Mỗi thay đổi được so với một mốc đã định; không đổi đồng thời toàn bộ đầu vào/loss/model rồi quy cải thiện cho riêng backbone.

## 2. “SOTA” nào thực sự so sánh được?

Tách ba loại bằng chứng:

| Loại bằng chứng | Có thể kết luận | Không được suy ra |
|---|---|---|
| Giải pháp HMS đoạt giải, test ẩn cùng cuộc thi | Có kinh nghiệm trực tiếp cho mục tiêu sáu xác suất | Điểm CV của họ sẽ lặp lại trên val của nhóm |
| Nghiên cứu HMS sau cuộc thi | Có phương pháp và thí nghiệm mới đáng tái lập | Một số accuracy cao hoặc KLD thấp là kỷ lục Kaggle |
| Foundation model/benchmark EEG tổng quát | Có checkpoint và cách transfer mới | Đã là model tốt nhất HMS khi chưa fine-tune/đánh giá đúng sáu lớp |

Danh sách ưu tiên là **đánh giá của chúng ta về độ phù hợp và khả năng triển khai**, không phải bảng xếp hạng điểm do các tác giả cùng chạy một protocol.

### Các nguồn và hướng đáng chạy

| Hướng | Bằng chứng chính | Tình trạng code/khả năng triển khai | Ưu tiên |
|---|---|---|---|
| EEG-to-image + EfficientNetV2-B3, theo VIPEEGNet | Bài HMS dùng biến đổi EEG học được và backbone vision pretrained | Tác giả dẫn notebook Kaggle; cần kiểm đủ phần train/weights, không mặc định đó là gói tái lập hoàn chỉnh | P1 |
| CWT scalogram + backbone ảnh | Đội Sony hạng 1 có CWT và ảnh waveform đa tỷ lệ | Có notebook train/inference được tác giả dẫn; chọn một nhánh vừa sức thay vì toàn ensemble | P1 |
| 1D CNN + Squeezeformer, thêm MelSpectrogram CNN | Đội hạng 3 có hai hướng này | Có repo train, nhưng công thức gốc có lọc dữ liệu/4 folds và khuyến nghị GPU 24 GB | P1 |
| 1D channel mixer + chất lượng kênh | Đội hạng 4 có mô hình tín hiệu và ensemble đa dạng | Có repo một phần của bilzard; không nhầm điểm của phần đó với điểm ensemble cả đội | P1/P2 |
| WaveNet + STFT + đặc trưng Kaggle spec | Đội hạng 15 có mô hình nhiều nguồn biểu diễn | Có code; chuyển ý tưởng phải giữ audit offset và nhãn của nhóm | P1/P2 |
| CBraMod | EEG foundation model ICLR 2025, attention theo không gian/thời gian | Có repo/checkpoint; cần adapter HMS, đúng patch/unit/montage | P2 |
| REVE | Foundation model NeurIPS 2025, code được phát hành năm 2026 | Có repo và model card; bản base 69,2M tham số, 200 Hz và vị trí điện cực | P2 |
| LaBraM / EEGPT | Các foundation model có code/checkpoint công khai | Dùng checkpoint rồi transfer; không pretrain foundation model từ đầu trên Kaggle | P2/P3 |
| DINOv2 + EEG Transformer + contrastive + Attention-Mamba | Bài 2026 có sáu lớp nhưng tập high-quality riêng | Có mô tả nghiên cứu; chưa xác minh gói train chính thức chạy lại trọn vẹn | P3 sau đối chứng fusion |
| KEEG-CL / LVLM + CLIP + BiMamba | Nghiên cứu mới 11/12/2026 | Bài dùng năm lớp và phụ thuộc sinh tri thức offline; link repo chưa đọc được trong khảo sát | Đọc/đối chứng ý tưởng, chưa ưu tiên |

Nguồn cạnh bảng: [VIPEEGNet](https://www.nature.com/articles/s41746-025-02154-4), [code được tác giả dẫn](https://www.kaggle.com/code/sunyuri/hms-vipeegnet); [Sony](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/discussion/492560); [hạng 3](https://github.com/darraghdog/kaggle-hms-3rd-place-solution); [hạng 4](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/writeups/aillis-go-bilzard-4th-place-solution), [code một phần](https://github.com/bilzard/kaggle-hms-public); [hạng 15](https://github.com/brendanartley/HMS-Competition); [CBraMod](https://github.com/wjq-learning/CBraMod); [REVE](https://brain.bzh/reve/), [weights](https://huggingface.co/brain-bzh/reve-base); [LaBraM](https://github.com/935963004/LaBraM); [EEGPT đúng bài masked representation](https://github.com/BINE022/EEGPT); [Attention-Mamba](https://www.frontiersin.org/journals/neurology/articles/10.3389/fneur.2026.1906078/abstract); [KEEG-CL](https://www.frontiersin.org/journals/neuroinformatics/articles/10.3389/fninf.2026.1971044/full).

**Lưu ý nguồn mới:** khảo sát EEG-FM-Compass năm 2026 cho thấy specialist còn cạnh tranh, linear probe thường chưa đủ và tăng kích thước không bảo đảm tăng generalization. Vì vậy checkpoint mới được xét bằng thí nghiệm, không thay kết luận chỉ vì tên foundation model. [EEG-FM-Compass](https://arxiv.org/abs/2601.17883).

**Giới hạn khả năng so sánh:** Attention-Mamba báo KLD 0,2103 trên 39.946 đoạn/1.063 bệnh nhân chất lượng cao, không phải score test ẩn trên toàn bộ protocol của nhóm. KEEG-CL bỏ Other và dùng bài toán năm lớp; không dùng accuracy của nó để tuyên bố thắng sáu lớp. Bài TFCANet 2026 cũng bỏ Other. Không chép các điểm này vào cột kết quả của nhóm. [Attention-Mamba](https://www.frontiersin.org/journals/neurology/articles/10.3389/fneur.2026.1906078/abstract), [KEEG-CL](https://www.frontiersin.org/journals/neuroinformatics/articles/10.3389/fninf.2026.1971044/full), [TFCANet](https://www.nature.com/articles/s41598-026-41636-7).

## 3. Phase 0 — khóa mục tiêu và cách đánh giá trước GPU

**Mục tiêu chính:** giảm mean KL giữa q = votes/sum(votes) và p = softmax(logits), trên đủ sáu lớp và mọi mẫu trong tập đánh giá đã khóa. Accuracy/F1 theo expert_consensus dùng để giải thích lỗi, không thay mục tiêu xác suất.

**Hai bảng so sánh:**

- Bảng A: năm backbone hiện hành, cùng input/recipe/random initialization; trả lời khác biệt kiến trúc trong một budget cố định.
- Bảng B: các hệ thống nâng cao, được đổi input/pretraining/loss nhưng khai báo rõ; trả lời phương pháp nào đáng dùng thực tế. Không quy cải thiện của bảng B cho riêng backbone.

Giữ mốc v7 để tái lập: 96.067 train / 10.733 val theo 1.755/195 bệnh nhân; CSV mapping SHA256 `097411c9163abb124ac8257d9955e3c895ba97d469c08ade2f1d84f6f082eb0c`. Đây là development để sàng lọc, không còn test nội bộ. Nhiều lần chọn phương pháp bằng val có thể làm kết quả lạc quan.

**Gate:** ghi experiment_id, nguồn, điều cần chứng minh, split hash, recipe và ngân sách trước khi train. Output: protocol.md/config + manifest; không tự tạo phép chia “đẹp hơn” sau khi nhìn loss.

## 4. Phase 1 — dữ liệu, tín hiệu và nhãn

### Cần kiểm và trình bày

- Số bệnh nhân/EEG/label_id, số đoạn mỗi bệnh nhân, mức chồng lấn cửa sổ. Không coi mọi dòng là độc lập.
- Hard consensus và trung bình soft votes theo lớp; tổng phiếu, entropy và agreement. Báo cả phân bố theo bệnh nhân.
- Thiếu kênh, NaN/Inf, flatline, tỷ lệ cửa sổ gần rỗng, các đoạn lặp. Không bỏ mẫu val khó để tăng điểm.
- Đúng offset EEG 50 giây và spectrogram 600 giây; nhãn gắn thời đoạn trung tâm cần xác minh theo metadata/tài liệu. Không áp một nhãn cho nhiều crop lệch xa mà không đánh giá tác động.
- Raw EEG: danh sách kênh, đơn vị, sampling rate, reference/bipolar montage và bộ lọc được version hóa. Loại EKG khỏi input EEG mặc định. Chọn 16 hay 18 kênh theo đúng từng phương pháp; không giả coi hai montage là cùng input.

**Thiết kế nhóm đề xuất:** dùng một recipe raw EEG chung cho nhánh specialist (ví dụ bipolar đã định, lọc 0,5–45 Hz, clipping/scale cố định được chốt trước), kiểm cạnh 0,5–20/40 Hz trong ablation riêng. Foundation model phải theo yêu cầu checkpoint, không ép chuẩn hóa của CNN vào mọi checkpoint. Cache đặc trưng với hash recipe và offset; chạy val/test bằng cùng transformation.

**Đầu ra báo cáo:** bảng kiểm dữ liệu, hình phân bố nhãn/phiếu/chất lượng, 6 ví dụ waveform+spec và sơ đồ montage. Gate: ID/offset/nhãn đúng, nhóm không rò rỉ, mọi mẫu đánh giá có policy xử lý đầu vào lỗi.

## 5. Phase 2 — loss và cách sử dụng độ bất đồng

| Loss/chiến lược | Mục đích kiểm chứng | Quyết định |
|---|---|---|
| KL thuần | Mốc đúng bài dự đoán phân bố phiếu | Bắt buộc |
| Soft CE | Kiểm tương đương mục tiêu xác suất khi cùng reduction/weight | Không cần train riêng cả bộ: Soft CE = KL + entropy(q), gradient theo logits giống nhau |
| Hybrid hiện tại | KL + 0,10 gated Hard CE + 0,05 gated Focal | Giữ đối chứng, chưa mặc định tốt hơn |
| KL + Hard CE; KL + Focal | Tách đóng góp hai thành phần phụ | Ablation trên một backbone cố định |
| Hard CE thuần | Đo mất mát khi nén phân bố chuyên gia thành consensus | Đối chứng có nhãn rõ, vẫn đánh giá KL |
| KL + cross-modal contrastive | Kiểm align raw EEG/spec có giúp fusion | Chỉ áp khi đã có hai nhánh và mẫu ghép đúng |
| All-data rồi fine-tune high-vote | Kiểm ảnh hưởng chất lượng nhãn trong train | Recipe riêng; val vẫn đầy đủ và có bảng subgroup high-vote |

Với hybrid, giữ gate số phiếu ≥10 và q(consensus)≥0,8, phụ loss chia trên toàn batch như v7. Không class-balance loss hoặc oversample mà không ghi rõ vì điều đó thay phân bố mục tiêu. Không cho train loss tổng hybrid và val KL vào cùng một thang rồi gọi khoảng cách là overfit.

Trong contrastive, cửa sổ chồng lấn/cùng bệnh nhân hoặc nhãn mềm gần nhau có thể thành false negative. Xây batch/positive-mask từ dữ liệu train, không truy cập nhãn outer test; thêm từng objective một thay vì gắn nhiều loss rồi chỉ báo tổng.

**Gate:** gradient hữu hạn, nhãn đúng, best epoch chọn bằng metric chốt trước. Output: bảng loss ablation, mỗi thành phần train loss và val KL, tỷ lệ gate, seed và paired difference.

## 6. Phase 3 — biểu diễn đầu vào trước khi tăng model

| Nhánh | Input | Mốc so sánh và câu hỏi |
|---|---|---|
| K | Kaggle spectrogram hiện hành: full + center | Giữ v7 làm mốc |
| E-STFT | STFT/Mel từ EEG raw đã lọc | Dùng cùng EEG window/nhãn; phổ tự tạo có bổ sung thông tin? |
| E-CWT | Scalogram CWT từ cùng cửa sổ EEG | So với STFT trên cùng canvas/backbone/khởi tạo để đo biểu diễn |
| R | EEG waveform dạng chuỗi | Mạng 1D có học hình thái bị phổ làm mất? |
| W | Waveform/EEG-to-image | So với R và E, không gọi là Kaggle spec |
| FM | Patch waveform theo checkpoint | Đúng sample rate, đơn vị và vị trí/channel order của model |

CWT/Sony là nguồn ý tưởng, không bắt buộc toàn bộ bộ biến đổi. Bắt đầu CWT + EfficientNetV2-B3 để giữ backbone khi so STFT/CWT; sau đó mới CWT + MaxViT-Tiny/Swin để kiểm kiến trúc. Không gọi “lợi ích CWT” nếu đồng thời chuyển B3 random sang MaxViT pretrained.

**Gate:** hình trước/sau chuẩn hóa đọc được, đủ sample val, transformation deterministic ở val/test, cache không chứa augmentation ngẫu nhiên hoặc thống kê fit từ val.

## 7. Phase 4 — model đơn, transfer learning và công bằng tài nguyên

### Lớp thứ nhất: đối chứng hiện có

Giữ Tiến–Small CNN, Nhương–ResNet18, Thảo–EfficientNet-B0, Mạnh–EfficientNetV2-B3, Kiên–ConvNeXt-Tiny; seed 42, input8, hybrid, random initialization và budget v7. EfficientNet-B2 là thử thêm, không cần coi là một họ phương pháp mới.

### Lớp thứ hai: ứng viên có căn cứ trực tiếp HMS

1. B3 ImageNet pretrained trên input cũ để tách lợi ích khởi tạo.
2. VIPEEGNet-inspired EEG-to-image + B3; lập thêm đối chứng raw backbone để tách embedding/khởi tạo.
3. Raw ResNet1D/TCN gọn, rồi CNN + Squeezeformer; downsample trước attention để tránh token sequence quá dài.
4. CWT + cùng B3, rồi MaxViT-Tiny. Chỉ scale Base/Large sau khi pilot bộ nhớ/thời gian và bằng chứng val có lợi.
5. 1D channel mixer hoặc WaveNet nếu còn tài nguyên và cần đa dạng hóa ensemble.

### Lớp thứ ba: hướng hiện đại cần adapter

CBraMod là ứng viên FM đầu tiên. Chạy linear probe (encoder frozen, head six logits) để kiểm adapter rồi fine-tune; báo cả hai, không kết luận mô hình yếu chỉ từ probe. REVE-Base là ứng viên tiếp theo khi vị trí kênh/nguồn pretrain/weights/memory được kiểm. LaBraM/EEGPT làm đối chứng bổ sung nếu CBraMod/REVE hứa hẹn. EEGPT trong kế hoạch là repo **BINE022/EEGPT**; không lẫn với bài autoregressive khác cùng tên.

Không train foundation model từ đầu. Ghi checkpoint/revision, dữ liệu pretrain và khả năng chồng với HMS. Không nạp HMS-fine-tuned weights đã thấy các bệnh nhân val rồi gọi là pretrained ngoài mẫu. Việc không thấy chữ HMS trong model card không chứng minh hoàn toàn không overlap; cần audit provenance.

Dùng hai cách báo công bằng: (a) cùng budget/recipe để đo thay kiến trúc; (b) mỗi hệ thống được tune một ngân sách đã khai báo để chọn giải pháp tốt. Không ép LR/patch/montage của CNN lên FM chỉ để gọi “cùng pipeline”. Chung sample/nhãn/split/metric; adapter và recipe của nhánh khác phải được ghi.

## 8. Phase 5 — fusion, học chất lượng, augmentation, distillation

Thứ tự triển khai:

1. Hai nhánh đơn trên cùng ID (raw và spec); sau đó trung bình xác suất cố định.
2. Concat embeddings + MLP sáu logits, giữ nguyên hai encoder và budget để có đối chứng fusion.
3. Cross-attention hoặc gating thay MLP.
4. Thêm cross-modal contrastive, rồi thử Mamba/attention trên token thật. Không chạy Mamba trên sequence chỉ một token và suy ra đã học được dynamics dài.
5. Curriculum high-vote, Mixup với q_mix=λq_a+(1−λ)q_b, EMA mỗi thứ là một ablation riêng.
6. Nếu ensemble mạnh nhưng nặng, distill thành student. Teacher của từng outer fold chỉ được fit trong outer-train; không dùng teacher full-data đã nhìn outer-test để sinh mục tiêu rồi báo cross-validation sạch.

Recipe high-vote phải nói rõ: giai đoạn đầu dùng mọi dòng train, giai đoạn fine-tune chỉ subset. Nó khác baseline v7 “mỗi epoch full fit đủ mọi dòng”; giữ hai recipe tách biệt. Không tự bỏ dữ liệu ít phiếu khỏi bảng val chính. Không tổng hợp label cả eeg_id khi có chuyển trạng thái rồi gọi đó là nhãn cửa sổ ban đầu.

**Gate:** cải thiện lặp lại, sample coverage không đổi và chi phí có lý. Nếu không tăng chất lượng, vẫn giữ kết quả âm để thuyết minh.

## 9. Phase 6 — đánh giá đáng tin khi còn nhiều thời gian

### Sàng lọc

Dùng đúng v7 90/10, MODE develop, một seed và budget cố định để loại các ứng viên lỗi/kém. Đánh dấu score là **development được dùng để chọn phương pháp**. Chưa chạy full_train cho tất cả ứng viên.

### Xác nhận shortlist

Đề xuất runner mới, tách version với v7: 5 outer folds theo patient_id, đủ coverage sáu lớp, metadata stratification trong khả năng grouping. Trong mỗi outer-train có inner patient validation cho early stopping và hyperparameter; outer-test không chọn epoch. Nếu checkpoint cuối outer được refit trên toàn outer-train thì epoch đã chốt từ inner trước đó.

- Khóa shortlist/recipe/search space trước lượt xác nhận; dùng cùng outer/inner mapping cho mọi ứng viên.
- Bắt đầu top 3 × 5 outer folds × 1 seed = **15 lượt fit cuối outer**; còn các lượt inner tune/refit, chưa tính vào 15.
- Với top 2, lặp thêm hai seed để có ba seed trên cùng outer folds: thêm **20 lượt fit cuối outer**, vẫn chưa tính chi phí inner. Không nhầm 3 seed trên một split là 3-fold CV.
- Mỗi sample có đúng một dự đoán ngoài outer-training cho mỗi seed; ghép OOF theo label_id. Báo pooled row-KL cùng patient-average KL, fold/seed variation.

Nếu muốn ước lượng hiệu năng của **toàn bộ quy trình chọn model**, model family/hyperparameters cũng phải được chọn bên trong inner loop của từng outer fold. Việc khóa shortlist từ development cũ rồi chạy CV trên cùng cohort hỗ trợ kiểm độ ổn định, nhưng không biến dữ liệu đã dùng nghiên cứu thành cohort hoàn toàn mới. Ghi rõ mức chọn lựa đã diễn ra; một test ngoài mới mới cho đánh giá độc lập hơn.

Không cân bằng bằng cách di chuyển bệnh nhân sau khi xem model. Khoảng cách phân bố là một kết quả cần báo, không có phép chia nào chứng minh model chắc chắn không overfit.

## 10. Phase 7 — ensemble, calibration và phân tích lỗi

- Equal-weight average của danh sách đã chốt là mốc ensemble không cần fit. Các model phải có cùng đủ ID và sáu cột cùng thứ tự.
- Học blend weights hoặc nhiệt độ/bias chỉ trên dữ liệu thuộc outer-train (dùng inner OOF hoặc calibration split). Sau đó đánh giá một lần outer-test. Tối ưu trên toàn OOF rồi báo lại chính OOF đó là lạc quan; không làm vậy cho bảng xác nhận.
- Tránh thử vô hạn trọng số theo public leaderboard. Test ẩn không phải tín hiệu để tune priors/loss.
- Phân nhóm số phiếu, agreement, consensus class, thiếu kênh và độ dài/cửa sổ. Val high-vote là subgroup định nghĩa trước, không thay denominator của all-label score.
- Patient-cluster paired bootstrap: resample cùng danh sách bệnh nhân cho hai model, giữ mọi cửa sổ của họ; tính CI chênh KL. Đây là sampling uncertainty, không bao gồm toàn bộ training uncertainty; báo riêng seed variation.
- Calibration cho nhãn mềm: soft-target Brier = mean sum_c(p_c−q_c)^2; reliability bin so p với q trung bình. Nếu dùng ECE/ROC/PR theo consensus, ghi rõ target hard, không thay thế soft-label KL.
- Hình giải thích: waveform+spec, q và p, occlusion vùng thời gian/tần số hoặc Grad-CAM. Báo là độ nhạy của model; không coi màu nóng là nhãn vị trí bệnh.

## 11. Phase 8 — full fit và đánh giá cuối trên cái gì?

| Kết quả | Dữ liệu dùng | Metric chính | Vai trò |
|---|---|---|---|
| Screening development | Val v7 10.733 dòng / 195 bệnh nhân | Mean KL sáu lớp | Chọn ứng viên, chấp nhận có selection bias |
| Confirmation CV | Outer-held-out patients của từng fold | Pooled OOF KL; CI paired theo bệnh nhân | Bằng chứng so sánh chính trong báo cáo, với giới hạn thiết kế nêu rõ |
| Phân tích khoa học | Cùng prediction OOF ngoài fold | Macro-F1/recall/AUROC/AUPRC, calibration, subgroup | Hiểu lỗi và độ tin cậy; không bịa nhãn test ẩn |
| Full-data production | 106.800 dòng có nhãn | Coverage, epochs, artifact/reload | Tạo model để nộp; không có điểm held-out từ val cũ |
| Kaggle | Test ẩn do nền tảng cung cấp lúc chấm | KL do Kaggle trả về | Kiểm chứng benchmark ngoài, lưu đúng version/loại score được trả |
| Chi phí | Cùng GPU/batch/input đã ghi | Params, VRAM, latency, thời gian end-to-end | Chọn giải pháp phù hợp tài nguyên |

KL = (1/N) Σ_i Σ_c q_ic log(q_ic/p_ic), q=0 đóng góp 0. Báo **KL càng thấp càng tốt**. Patient-average KL là trung bình KL mỗi bệnh nhân rồi trung bình bệnh nhân, một số đo phụ khác trọng số với row-KL. Macro-F1/precision/recall/confusion dùng expert_consensus; AUROC/AUPRC one-vs-rest phải ghi support và cách xử lý lớp vắng.

**Quy tắc chọn cuối đề xuất:** ưu tiên outer OOF KL và paired improvement trên cùng bệnh nhân, kiểm ổn định seed/fold. Nếu chênh nhỏ/CI chưa tách zero, không gọi thắng chắc; cân bằng latency, VRAM và độ đơn giản. Không yêu cầu đồng thời KL/F1/accuracy đều thắng. Chốt trước khi xem điểm Kaggle của bản cuối.

Full fit chỉ cho hệ thống đã chốt: recipe/epoch/curriculum được chọn trong development/CV, khởi tạo theo recipe rồi dùng toàn bộ dữ liệu có nhãn. Nếu chọn full refit ensemble thì train mọi thành viên cần thiết; nếu dùng fold ensemble thì từng model học một phần và ensemble bao phủ training cohort, phải ghi đúng, không gọi mỗi model là đã fit đủ 100%.

Cuộc thi chính kết thúc 08/04/2024; trang hiện có Late Submission, nhưng quyền/chế độ score tùy tài khoản. Không hứa một late submission mới sẽ trả private score như tác giả năm 2024. Chỉ ghi score mà Kaggle thực sự trả. Public example một dòng chỉ kiểm file. Nếu không nộp được, kết luận bằng confirmation CV và ghi chưa có external hidden-test score. [Trang competition](https://www.kaggle.com/c/hms-harmful-brain-activity-classification).

## 12. Ma trận chạy và phân công đề xuất

Danh mục có ID/parent/nguồn ở [experiment_plan.json](../artifacts/hms_research_plan/experiment_plan.json). Chạy theo gate, không chạy toàn bộ tổ hợp loss × representation × model × seed.

| Đợt | Cần làm | Điều kiện chuyển tiếp |
|---|---|---|
| A | Audit + năm backbone v7 development | Output thật và hash khớp, coverage đủ |
| B | B3: loss decomposition, masking, view, pretrained | Tách được hiệu ứng thay từng thành phần |
| C | STFT/CWT cùng backbone, raw 1D, EEG-to-image | Ghép đúng ID và có đối chứng modality |
| D | Squeezeformer, CWT-MaxViT, một FM probe/FT | Top ứng viên có lợi ích/cost rõ |
| E | Fusion cơ bản → attention/contrastive/Mamba; curriculum | Chỉ thêm module sau khi nhánh đơn hoạt động |
| F | Shortlist 5 outer folds, thêm seed, ensemble/calibration | Không dùng outer-test cho tuning |
| G | Full fit + offline inference + báo cáo | Recipe khóa, log/checkpoint/provenance đầy đủ |

Phân công thêm **để thảo luận triển khai**, giữ nguyên sở hữu năm notebook gốc: Tiến phụ trách data/protocol/loss và bảng ablation; Nhương raw 1D/Squeezeformer; Thảo STFT/CWT; Mạnh EEG-to-image/VIPEEGNet và pretrained; Kiên foundation-model pilot cùng tổng hợp OOF/ensemble, cả nhóm cùng kiểm đánh giá để tránh một người gánh toàn bộ. Các hướng mới chưa có notebook chạy sẵn; chia thành notebook chuẩn bị đặc trưng, train theo recipe và evaluation chung khi triển khai.

Mỗi run bàn giao: config; environment; model/pretraining provenance; split/meta/feature hashes; patient list; best/last/final weights theo stage; history + từng loss term; log/traceback; predictions có label_id; metrics/figures; GPU time/VRAM/latency và version Kaggle. Không đưa data hoặc checkpoint lên GitHub.

## 13. Bộ bảng/hình và slide sẽ viết từ kết quả

1. Bảng dữ liệu và phân bố phiếu/chất lượng, cả train/val/outer folds.
2. Bảng A năm backbone random, cùng recipe.
3. Bảng B specialist/pretrained/FM/fusion, ghi rõ input và budget.
4. Bảng ablation từng thành phần, cùng split/seed, kèm ΔKL và CI khi có.
5. Confusion matrix và precision/recall từng lớp; lỗi theo agreement/votes.
6. Learning curve, calibration/Brier và đồ thị chi phí–chất lượng.
7. Ví dụ waveform/spec/occlusion và dự đoán phân bố, có ca sai.
8. Bảng final: confirmation CV, Kaggle score được trả thực tế, số model và chi phí. Không trộn external score với CV trong một cột.

Dàn ý slide chi tiết: [SLIDE_OUTLINE.md](../reports/hms_research_survey_20261221/SLIDE_OUTLINE.md). Nguồn có mức kiểm chứng: [SOURCES.md](../reports/hms_research_survey_20261221/SOURCES.md). Không điền số của paper vào ô “kết quả nhóm”; mọi score thí nghiệm hiện để trống cho đến khi chạy thật.
