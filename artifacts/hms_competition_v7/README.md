# V7 development split và full fit

Dùng train_folds.csv đã khóa (fold 1 = development validation, tất cả fold khác = development train). Không giữ test nội bộ. Phase full fit phải dùng **mọi dòng** bất kể fold; fold 0 cũ cũng được học. Manifest riêng v7 ngăn trộn checkpoint/ngữ nghĩa split cũ.

Development: 96.067/10.733 dòng, 1.755/195 bệnh nhân. Full: 106.800 dòng/1.950 bệnh nhân. Checksum mapping 097411c9163abb124ac8257d9955e3c895ba97d469c08ade2f1d84f6f082eb0c. [Giao thức đầy đủ](../../docs/COMPETITION_V7.md).
