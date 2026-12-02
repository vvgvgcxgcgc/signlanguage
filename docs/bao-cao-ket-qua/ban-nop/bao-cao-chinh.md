---
co_quan: SỞ GIÁO DỤC VÀ ĐÀO TẠO NINH BÌNH
truong: TRƯỜNG [TÊN TRƯỜNG]
loai: BÁO CÁO KẾT QUẢ THỰC HIỆN DỰ ÁN
de_tai: NHẬN DIỆN NGÔN NGỮ KÝ HIỆU TIẾNG VIỆT BẰNG CÁC MẠNG NƠ-RON NHÂN TẠO, HỖ TRỢ GIAO TIẾP CHO NGƯỜI ĐIẾC
tac_gia: [Họ và tên – Lớp] | [Họ và tên – Lớp]
huong_dan: [Họ và tên người hướng dẫn]
noi_ngay: Ninh Bình, ngày … tháng 12 năm 2026
---

## PHẦN A: XÁC ĐỊNH VẤN ĐỀ

Theo Tổ chức Y tế Thế giới, đến năm 2050 có gần 2,5 tỷ người suy giảm thính lực [1]. Việt Nam có khoảng 116.000 trẻ em Điếc [3], và tỷ lệ khuyết tật ở người từ 2 tuổi trở lên năm 2023 là 6,11% [2]. Ngôn ngữ ký hiệu là cầu nối của cộng đồng Điếc, nhưng người nghe hiếm khi biết ngôn ngữ này, nên các việc như khám bệnh hay làm thủ tục thường cần phiên dịch hoặc người thân đi cùng.

Các công cụ hiện có đều có giới hạn: phiên dịch viên ít và chi phí cao; găng tay cảm biến cần phần cứng riêng; ứng dụng nhận diện chữ cái buộc người dùng đánh vần; từ điển video QIPEDC [3] chỉ dùng để tra cứu. Với tiếng Việt, nghiên cứu nhận diện ở cấp từ còn ít và hầu như chưa có công trình đi từ mô hình đến sản phẩm chạy bằng webcam.

**Bài toán của đề tài:** xây dựng hệ thống nhận diện ngôn ngữ ký hiệu tiếng Việt ở cấp từ, chỉ cần webcam và máy tính thường, hiển thị từ nhận được thành chữ để người nghe hiểu người Điếc.

**Ý nghĩa:** giảm phụ thuộc vào phiên dịch trong các trao đổi ngắn với chi phí thấp (kinh tế); mở thêm kênh giao tiếp và hỗ trợ người học ký hiệu (xã hội); xử lý ngay trên máy, chỉ dùng toạ độ khớp nên không lưu hình ảnh khuôn mặt (quyền riêng tư); cung cấp phép so sánh có hệ thống nhiều kiến trúc trên dữ liệu tiếng Việt (khoa học).

## PHẦN B: NGHIÊN CỨU ĐỀ XUẤT GIẢI PHÁP

### I. Mục tiêu, phương pháp nghiên cứu

#### 1. Mục tiêu nghiên cứu

- Xây dựng và so sánh có hệ thống 7 họ mô hình phân loại ký hiệu cấp từ từ chuỗi khung xương, trong đó có hai hướng cải tiến của nhóm: **MultiRate-Attn-STGCN** và **AnchorGCN**.
- Xây dựng sản phẩm dùng webcam, tự tách từng ký hiệu trong luồng video, chạy trên CPU.
- Trả lời bốn câu hỏi nghiên cứu: **CH1** mô hình đồ thị có vượt mô hình chỉ dùng thông tin thời gian không; **CH2** điểm chân có giúp phân loại không; **CH3** vì sao một số cặp ký hiệu hay nhầm và cách giảm lỗi; **CH4** mô hình dùng được đến đâu với video từ nguồn khác.

#### 2. Phương pháp nghiên cứu

- **Nghiên cứu lí thuyết:** cấu tạo ký hiệu và các hướng nhận diện [4][5][6], ước lượng tư thế, mạng đồ thị [7][8][12][20], mạng thời gian [9], Transformer [21], mô hình đa tốc độ [22].
- **Thực nghiệm:** huấn luyện mọi mô hình với cùng dữ liệu và cùng cấu hình; thí nghiệm cắt bỏ, mỗi lần chỉ thay một yếu tố.
- **Phân tích, đánh giá:** nhiều nhóm chỉ số (độ chính xác, tổng quát khác miền, độ tin cậy, tốc độ), khoảng tin cậy 95% bằng bootstrap, kiểm định McNemar, đối chiếu lỗi với video gốc.

![Hình 1. Quy trình nghiên cứu|14](../../trinh-bay-y-tuong/so-do/hinh-3-quy-trinh-nghien-cuu.gif)

*Hình 1. Quy trình nghiên cứu năm bước*

### II. Kiến thức nền

Mục này chỉ nêu ý chính; giải thích chi tiết và công thức ở **Phụ lục A.1**.

- **Ngôn ngữ ký hiệu** là ngôn ngữ hoàn chỉnh. Mỗi ký hiệu gồm năm thành phần diễn ra cùng lúc: hình dạng bàn tay, vị trí, chuyển động, hướng lòng bàn tay và nét mặt [4]. Vì vậy hệ thống phải nhìn cả thân trên, hai bàn tay và sự thay đổi theo thời gian.
- **Ước lượng tư thế bằng MediaPipe:** từ ảnh màu thường, MediaPipe Pose tìm 33 điểm cơ thể [11], MediaPipe Hands tìm 21 điểm mỗi bàn tay [10]. Nhóm thêm điểm cổ, được bộ **76 điểm** (Hình 2). Khung xương giữ lại tư thế và chuyển động, bỏ phông nền và khuôn mặt.

![Hình 2. Khung xương 76 điểm|15](../bieu-do/hinh-kn-khung-xuong-that.png)

*Hình 2. Ảnh gốc, khung xương 76 điểm và ba nhóm điểm. Ảnh từ bộ dữ liệu VSL400 [19]*

- **Mạng nơ-ron trên đồ thị (GCN):** khung xương là một đồ thị, khớp là đỉnh, xương là cạnh. Mỗi lớp GCN cập nhật một khớp bằng thông tin các khớp lân cận, rồi tích chập thời gian gom thông tin qua các khung (Hình 3). ST-GCN dùng đồ thị cố định [7], AAGCN học thêm cạnh từ dữ liệu [12][20], CTR-GCN tinh chỉnh đồ thị cho từng kênh đặc trưng với rất ít tham số [8]. MS-TCN chỉ dùng tích chập thời gian [9], được chọn làm mốc so sánh.

![Hình 3. Nguyên lý GCN|15](../bieu-do/hinh-gcn-nguyen-ly.png)

*Hình 3. Nguyên lý của mạng nơ-ron trên đồ thị, minh hoạ trên khung xương người*

- **Chỉ số đánh giá:** Top-1, Top-5 (từ đúng nằm trong 1 hoặc 5 dự đoán đầu); **Macro-F1** (trung bình F1 của mọi từ, chỉ số chính); ECE (độ lệch giữa độ tin cậy báo ra và độ chính xác thật) [23]; độ phủ và độ chính xác khi chỉ trả lời lúc độ tin cậy ≥ ngưỡng *τ*.
- **Nghiên cứu cho tiếng Việt:** các công trình trước nhận diện chữ cái từ điểm bàn tay [15], tập trung sinh dữ liệu [13], cần nhiều camera [16], hoặc công bố bộ dữ liệu VSL400 [18][19]; chưa có công trình so sánh có hệ thống các mô hình đồ thị và đi đến sản phẩm webcam.

### III. Đề xuất và lựa chọn giải pháp

| Tiêu chí | Phiên dịch viên | Găng tay cảm biến | Video RGB, đa phương thức [6] | Nhận diện chữ cái | **Giải pháp của đề tài** |
|---|---|---|---|---|---|
| Trao đổi trực tiếp | Có | Có | Có | Phải đánh vần | **Có, theo từng từ** |
| Thiết bị | Không | Phần cứng riêng | GPU, có khi cần camera độ sâu | Camera | **Webcam, CPU** |
| Chi phí | Cao | Trung bình | Cao | Thấp | **Thấp** |
| Quyền riêng tư | Tốt | Tốt | Phải xử lý ảnh người dùng | Xử lý ảnh | **Chỉ dùng toạ độ khớp** |
| Sẵn có mọi lúc | Không | Có | Có | Có | **Có** |

*Bảng 1. So sánh các giải pháp (đánh giá định tính của nhóm)*

Nhóm chọn giải pháp **trích khung xương bằng MediaPipe, phân loại bằng mạng nơ-ron trên đồ thị**: chỉ cần một webcam, chạy trên CPU, không lưu hình ảnh người dùng.

## PHẦN C: TÍNH TOÁN VÀ THIẾT KẾ

### I. Thiết kế sơ đồ khối

![Hình 4. Kiến trúc tổng quan|16](../../trinh-bay-y-tuong/so-do/hinh-1-tong-quan-he-thong.gif)

*Hình 4. Kiến trúc tổng quan: luồng suy luận thời gian thực (trên) và luồng huấn luyện (dưới)*

Hệ thống gồm sáu khối: **thu nhận hình ảnh** (OpenCV, cắt vuông 224×224); **trích khung xương** (MediaPipe, 76 điểm); **tách ký hiệu** (PoseStateMLP và hàng đợi cử chỉ); **chuẩn hoá** (theo vai, nội suy về 64 khung); **phân loại** (PyTorch, trả về 5 ứng viên); **giao diện** (hiển thị chữ, độ tin cậy, yêu cầu ký lại khi cần).

### II. Dữ liệu và tiền xử lý

- **Dữ liệu:** bộ VSL400 gồm 74.259 clip, 400 gloss, 28 người ký, có cả người Điếc [18][19]. Nhóm dùng góc quay chính diện, giữ các gloss có ít nhất 20 clip huấn luyện: còn **422 nhãn**, 20.698 clip train và 5.163 clip test. Thêm 124 clip của 50 từ chưa học để kiểm tra từ ngoài từ vựng, và **252 clip QIPEDC** [17] (147 gloss chung) làm dữ liệu khác nguồn.
- **Chuẩn hoá theo vai:** tịnh tiến về trung điểm hai vai *c<sub>t</sub>* và chia cho độ rộng vai *s*, nên người đứng gần hay xa, cao hay thấp đều có cùng thang đo:

![Công thức (1)](../../trinh-bay-y-tuong/cong-thuc/cong-thuc-01.png)

- Mỗi điểm có thêm **cờ hợp lệ** (1 nếu nhận được, 0 nếu mất), nên đầu vào có 4 kênh *(x, y, z, v)*; clip được nội suy về *T* = 64 khung.
- **Tăng cường dữ liệu:** cắt thời gian, co giãn, xoay, thêm nhiễu; không lật trái phải vì tay thuận là một phần của ký hiệu. Chi tiết ở **Phụ lục A.2**.

### III. Thiết kế mô hình và huấn luyện

![Hình 5. Khung mô hình dùng chung|16](../../trinh-bay-y-tuong/so-do/hinh-4-kien-truc-mo-hinh.gif)

*Hình 5. Khung mô hình dùng chung: 9 khối không gian – thời gian, các nhánh chỉ khác nhau ở cách xây dựng đồ thị*

| Nhóm | Mô hình | Ý tưởng chính |
|---|---|---|
| Mốc so sánh | MS-TCN [9] | Chỉ tích chập thời gian, không dùng đồ thị |
| Mạng đồ thị | ST-GCN [7], CTR-GCN [8], AAGCN [12] | Đồ thị cố định / tinh chỉnh theo kênh / học thêm cạnh và attention |
| Khác họ | Transformer [21] | Attention trên chuỗi khung |
| **Đề xuất** | **MultiRate-Attn-STGCN** | Nhìn clip ở ba tốc độ 32, 64, 96 khung, gộp bằng attention, để bắt khác biệt về nhịp |
| **Đề xuất** | **AnchorGCN-A** | Thêm vị trí bàn tay so với 8 mốc ở tai, mắt, miệng, đầu, cổ, vai, để phân biệt điểm chạm trên mặt |
| **Đề xuất** | **CTR-GCN-BT** | Cân bằng lại CTR-GCN, chuyển bớt năng lực sang phần thời gian |

*Bảng 2. Các mô hình được so sánh*

Mọi mô hình dùng chung cấu hình: 70 epoch, SGD (lr 0,1), batch 128 trên 2 GPU T4, label smoothing 0,1, EMA 0,999; mô hình được chọn theo Macro-F1. Nhờ vậy chênh lệch đo được phản ánh kiến trúc chứ không phải cách huấn luyện. Tổ hợp mô hình lấy trung bình xác suất của các thành viên. Chi tiết ở **Phụ lục A.3**.

### IV. Tách ký hiệu thời gian thực

![Hình 6. Tách ký hiệu thời gian thực|15](../../trinh-bay-y-tuong/so-do/hinh-5-tach-ky-hieu-thoi-gian-thuc.gif)

*Hình 6. Tách ký hiệu liên tiếp từ luồng webcam*

Webcam là luồng liên tục, nên mạng nhỏ **PoseStateMLP** ước lượng xác suất người dùng đang ký ở mỗi khung. Khi xác suất vượt 0,3, các khung hợp lệ vào hàng đợi; khi người dùng về tư thế nghỉ, clip được đóng lại, chuẩn hoá và phân loại. Clip có quá nửa số khung lỗi bị yêu cầu ký lại.

## PHẦN D: THỰC NGHIỆM, KẾT QUẢ VÀ ĐÁNH GIÁ

### I. Triển khai thực nghiệm

Nhóm huấn luyện trên GPU đám mây Kaggle (2 × Tesla T4), chia thí nghiệm cho 5 tài khoản chạy song song và huấn luyện tiếp từ checkpoint khi phiên bị ngắt. Tổng cộng **79 phiên, khoảng 320 giờ GPU, 14 mô hình**. Checkpoint tốt nhất của cả 14 mô hình được chấm lại trên máy cá nhân, lệch không quá 0,05 điểm so với khi huấn luyện. Đường học và thời gian huấn luyện ở **Phụ lục A.4**.

### II. Kết quả nghiên cứu, đánh giá

#### 1. Kết quả tổng hợp

| Mô hình | Tham số | VSL400 Top-1 | VSL400 Top-5 | VSL400 Macro-F1 | QIPEDC Top-1 | QIPEDC Top-5 | CPU / clip |
|---|---:|---:|---:|---:|---:|---:|---:|
| MS-TCN (mốc) | 0,71 M | 92,70 | 98,39 | 93,20 | 54,37 | 71,43 | 1,4 ms |
| Transformer | 5,18 M | 90,78 | 98,02 | 91,33 | 55,56 | 68,65 | 2,7 ms |
| AAGCN | 3,92 M | 93,18 | 98,31 | 93,62 | 61,11 | **74,21** | 21,7 ms |
| ST-GCN | 3,30 M | 94,29 | 98,61 | **94,72** | 59,52 | 71,83 | 20,6 ms |
| CTR-GCN | 1,67 M | **94,33** | 98,53 | 94,68 | 59,92 | 71,83 | 31,2 ms |
| MultiRate-Attn-STGCN (đề xuất) | 5,21 M | 93,49 | 98,26 | 93,78 | 57,14 | 71,03 | 17,9 ms |
| CTR-GCN-BT (đề xuất) | 2,26 M | 93,84 | **98,62** | 94,17 | 58,33 | 71,43 | 26,6 ms |
| AnchorGCN-A (đề xuất) | 1,68 M | 93,80 | 98,57 | 94,20 | 57,94 | 70,24 | 32,8 ms |
| **Tổ hợp 4 mô hình** | 12,44 M | **95,08** | **98,78** | **95,44** | **61,90** | 72,62 | 96,4 ms |

*Bảng 3. Kết quả chính (%). VSL400 test: 5.163 clip, 422 từ; QIPEDC: 252 clip khác nguồn, 147 từ chung. Tổ hợp 4 mô hình gồm ST-GCN, CTR-GCN, CTR-GCN-BT và MultiRate. CPU Apple M4, chưa gồm MediaPipe. Bảng đầy đủ 14 mô hình kèm khoảng tin cậy ở Phụ lục A.5*

- **Độ chính xác cao:** mô hình đơn tốt nhất đạt **Top-1 94,3%** và **Macro-F1 94,7%** trên 422 từ (đoán ngẫu nhiên chỉ đúng 0,24%). **Top-5 đạt khoảng 98,5%**: khi giao diện gợi ý 5 từ, gần như luôn có từ đúng. **Tổ hợp 4 mô hình**, gồm hai mô hình đề xuất, đạt **Macro-F1 95,4%**, cao nhất trong mọi cấu hình, và tăng số từ được nhận đúng toàn bộ từ 185 lên 215.
- **Trả lời CH1:** ST-GCN và CTR-GCN hơn mốc MS-TCN khoảng **1,5 điểm Macro-F1**, khoảng tin cậy 95% hai bên không chồng lấn. Cấu trúc đồ thị của cơ thể giúp ích thật.
- **Nhẹ và nhanh:** CTR-GCN chỉ có 1,67 triệu tham số (6,7 MB) và phân loại một ký hiệu trong khoảng 30 ms trên CPU, trong khi một ký hiệu dài trung bình 2,61 giây [19]. **Sản phẩm không cần GPU.**
- **Trả lời CH2:** bỏ hay giữ 8 điểm chân chỉ làm Macro-F1 trên VSL400 thay đổi từ −0,34 đến +0,27 điểm, còn trên video khác nguồn thì giữ chân làm 3/4 họ mô hình giảm. Sản phẩm vì vậy bỏ điểm chân (Phụ lục A.6).

#### 2. Các cặp ký hiệu dễ nhầm và hiệu quả của mô hình đề xuất (CH3)

Nhóm xem lại video của các cặp hay nhầm nhất và thấy **hai ký hiệu trong mỗi cặp có vị trí và quỹ đạo tay gần như trùng nhau**, chỉ khác ở chi tiết nhỏ: nhịp chuyển động, điểm chạm trên mặt hoặc hình dạng bàn tay. Ngoài ra MediaPipe mất bàn tay ở 29% số khung khi tay giơ cao hơn vai, nhiều nhất khi tay áp lên mặt. Phân tích từng cặp bằng khung hình và quỹ đạo tay ở **Phụ lục A.7**.

| Cặp (chiều nhầm) | Điểm khác nhau | MS-TCN | ST-GCN | CTR-GCN | **MultiRate** | **CTR-GCN-BT** | **AnchorGCN-A** |
|---|---|---:|---:|---:|---:|---:|---:|
| Nhẹ → Bây giờ (17 clip) | Nhịp chuyển động | 5 | 5 | 6 | **1** | 4 | 6 |
| Bánh tét → Bánh chưng (14) | Động tác ngón | 6 | 1 | 1 | **0** | 3 | 4 |
| Cô → Chị (15) | Điểm chạm trên mặt | 3 | 2 | 4 | 2 | 2 | **1** |
| Chị → Cô (16) | Điểm chạm trên mặt | 7 | 6 | 5 | 5 | 5 | 6 |
| Xôi → Ướt (15) | Tay sát má hay lệch ra | 6 | 4 | 5 | 4 | 5 | 5 |
| Con heo → Dơ (15) | Hình dạng bàn tay | 4 | 7 | 7 | **2** | 4 | 5 |
| Dơ → Con heo (15) | Hình dạng bàn tay | 9 | 9 | 7 | 9 | 8 | 9 |
| Không cần → Đắng (12) | Khẩu hình | 4 | 4 | 4 | 4 | **3** | 4 |
| **Tổng 14 chiều nhầm** | | 60 | 55 | 55 | **41** | 50 | 55 |
| **Top-1 trên 202 clip khó (%)** | | 62,9 | 66,3 | 68,8 | **70,8** | 69,3 | 67,8 |

*Bảng 4. Số clip bị đoán thành đúng từ còn lại của cặp (càng nhỏ càng tốt). Bảng đầy đủ 14 chiều ở Phụ lục A.7*

![Hình 7. Mô hình đề xuất trên các cặp khó|15](../bieu-do/hinh-20-de-xuat-cap-kho.png)

*Hình 7. Top-1 trên 202 clip khó (trái) và theo loại khác biệt giữa hai từ (phải)*

- **MultiRate-Attn-STGCN giảm 25% số lần nhầm ở các cặp khó** (41 so với 55 của ST-GCN và CTR-GCN) và có Top-1 cao nhất trên các clip này (70,8%). So với mốc MS-TCN, cải thiện có ý nghĩa thống kê (McNemar, p = 0,007). Ở nhóm khác nhau về nhịp, mô hình đạt **86,7%**, so với 80,0% của ST-GCN, CTR-GCN; lỗi Nhẹ → Bây giờ giảm từ 6/17 xuống **1/17**, Bánh tét → Bánh chưng về **0**. Đây đúng là loại lỗi mà ba nhánh tốc độ được thiết kế để giải quyết.
- **AnchorGCN-A** cải thiện ở nhóm điểm chạm trên mặt (69,6% so với 67,4% của CTR-GCN), giảm Cô → Chị từ 4/15 xuống **1/15**. **CTR-GCN-BT** đứng thứ hai về số lần nhầm (50).
- **Các đề xuất sửa được lỗi của mô hình mốc:** trong 293 clip CTR-GCN đoán sai, MultiRate đoán đúng **96 clip (32,8%)**; trong 295 clip ST-GCN đoán sai, AnchorGCN-A đoán đúng **89 clip (30,2%)**, nhiều nhất trong mọi mô hình. Phần đoán đúng thêm tập trung vào đúng các cặp khó: 39% lần đúng thêm của MultiRate rơi vào 20 từ chỉ chiếm 5,5% tập test. Vì vậy tổ hợp có các mô hình đề xuất đạt kết quả cao nhất (Phụ lục A.13).

#### 3. Video khác nguồn và cơ chế an toàn (CH4)

| Mô hình | ECE QIPEDC | VSL400: phủ / đúng | QIPEDC: phủ / đúng | Chấp nhận nhầm từ chưa học |
|---|---:|---:|---:|---:|
| ST-GCN | 11,9 | 87,6 / 97,5 | 48,4 / 85,2 | 18,5 |
| CTR-GCN | 8,4 | 93,3 / 96,8 | 51,6 / 86,9 | 15,3 |
| **MultiRate-Attn-STGCN** | **7,0** | 87,8 / 97,5 | 40,1 / **90,1** | **8,9** |
| **AnchorGCN-A** | 9,8 | 92,6 / 96,9 | 57,5 / 84,1 | 17,7 |
| **CTR-GCN-BT** | 17,5 | **93,8** / 96,6 | **66,3** / 79,0 | 25,0 |
| **Tổ hợp 4 mô hình** | 9,7 | 90,0 / **98,0** | 50,0 / **91,3** | **6,5** |

*Bảng 5. Kết quả (%) khi hệ thống chỉ trả lời lúc độ tin cậy ≥ τ = 0,7, còn lại đề nghị ký lại hoặc gợi ý 5 từ. "Phủ" là tỷ lệ được trả lời, "đúng" là độ chính xác khi trả lời*

- Trên 252 video QIPEDC khác hẳn về người ký, phông nền và cách quay, mô hình vẫn nhận đúng khoảng **60% (tổ hợp 61,9%)**, và **71–74%** có từ đúng trong 5 từ gợi ý với các mô hình chính (Bảng 3). Chuẩn hoá theo vai đã loại bỏ phần lớn khác biệt về vị trí và kích thước người ký.
- **Ngưỡng từ chối biến mô hình thành sản phẩm đáng tin cậy:** với *τ* = 0,7, khi trả lời, CTR-GCN đúng **86,9%**, MultiRate đúng **90,1%** và tổ hợp đúng **91,3%** trên video khác nguồn; trên VSL400 tổ hợp đúng **98,0%**. Tổ hợp chỉ chấp nhận nhầm 6,5% ký hiệu chưa học.
- **MultiRate là mô hình đơn đáng tin nhất trên video lạ:** ECE thấp nhất (7,0%), đúng nhiều nhất khi trả lời (90,1%) và chỉ chấp nhận nhầm 8,9% từ chưa học. Phân tích chi tiết ở Phụ lục A.10, A.11.

![Hình 8. Ví dụ nhận diện đúng|14](../bieu-do/hinh-dung-1.png)

*Hình 8. Ký hiệu "Cảm ơn", "Xin lỗi", "Bác sĩ" được nhận đúng với độ tin cậy 94–98%. Ảnh từ bộ dữ liệu VSL400 [19], vùng mặt đã được làm mờ*

#### 4. Những ký hiệu mô hình nhận tốt

Với CTR-GCN, **185/422 từ (44%) được nhận đúng toàn bộ** trên tập test (F1 = 1) và **290 từ đạt F1 ≥ 0,95**; xác suất của từ đúng thường vượt trội (94–98%), từ đứng thứ hai chỉ khoảng 0,1%. Nhóm so sánh đặc điểm của nhóm từ này với 30 từ có F1 thấp nhất:

| Đặc điểm (CTR-GCN, toàn bộ clip test) | 185 từ F1 = 1 | 30 từ F1 thấp nhất |
|---|---:|---:|
| Tỷ lệ khung dùng cả hai tay | **62%** | 36% |
| Tỷ lệ mất bàn tay khi tay giơ cao hơn vai | **21%** | 31% |
| Độ dài quỹ đạo cổ tay (số lần độ rộng vai) | 4,9 | 4,5 |

*Bảng 6. Đặc điểm của nhóm từ được nhận tốt nhất và nhóm từ kém nhất*

Mô hình mạnh nhất ở các ký hiệu **dùng hai tay** và có **vị trí tay rõ so với thân**, vì đồ thị khung xương mô tả tốt quan hệ giữa hai tay và các bộ phận lớn. Điều quyết định không phải tay đi xa hay gần mà là tay đi **đến đâu** và **bao nhiêu tay** tham gia. Khả năng này giữ được cả trên video khác nguồn (Hình 9): mô hình nhận đúng 151/252 clip QIPEDC, nhiều clip với độ tin cậy trên 93%, dù phông nền, người ký, trang phục và khoảng cách đến camera đều khác VSL400. Ví dụ đầy đủ ở Phụ lục A.8 và A.10.

![Hình 9. Nhận đúng trên video khác nguồn|12](../bieu-do/hinh-dung-qipedc.png)

*Hình 9. Video QIPEDC khác nguồn được nhận đúng: "Trà", "Ô tô", "Khám bệnh", "Con mèo". Ảnh từ video QIPEDC [17], vùng mặt đã được làm mờ*

### III. Ưu điểm

- **Độ chính xác cao:** Top-1 94,3%, Top-5 98,5%, Macro-F1 94,7% trên 422 từ; tổ hợp đạt Macro-F1 95,4%; 215 từ được nhận đúng toàn bộ.
- **Nhẹ, nhanh, rẻ:** 1,7 triệu tham số, khoảng 30 ms mỗi ký hiệu trên CPU; chỉ cần một webcam, không cần găng tay, camera độ sâu hay máy chủ.
- **Bảo vệ quyền riêng tư:** chỉ xử lý toạ độ khớp, không lưu hay gửi hình ảnh người dùng.
- **Đề xuất có tác dụng rõ ở đúng chỗ nhắm tới:** MultiRate giảm 25% lỗi ở các cặp khó và đúng 90,1% khi trả lời trên video lạ; AnchorGCN-A và MultiRate sửa được 30–33% lỗi của mô hình mốc.
- **An toàn khi sử dụng:** ngưỡng từ chối và 5 từ gợi ý giúp hệ thống biết khi nào nên hỏi lại thay vì đoán sai.
- **Kết luận có cơ sở khoa học:** 14 mô hình được so sánh trên cùng quy trình, có khoảng tin cậy, kiểm định thống kê, đánh giá khác nguồn, và lỗi được giải thích bằng chính video gốc.

### IV. Hạn chế

- Độ chính xác giảm khi đổi nguồn video (từ khoảng 94% xuống khoảng 60% Top-1); hệ thống bù lại bằng ngưỡng từ chối và 5 từ gợi ý.
- Tập test VSL400 được dùng để chọn checkpoint, nên số liệu cùng miền là cận trên; số liệu QIPEDC không tham gia chọn mô hình.
- Một số cặp khác nhau ở hình dạng bàn tay hoặc khẩu hình (Dơ – Con heo, Không cần – Đắng) cần thêm điểm chi tiết trên mặt và bàn tay.

## PHẦN E: KẾT LUẬN

Nhóm đã xây dựng quy trình hoàn chỉnh từ video đến chữ cho ngôn ngữ ký hiệu tiếng Việt, huấn luyện và đánh giá 14 mô hình trên 422 từ. Mô hình tốt nhất đạt Top-1 94,3% với 1,7 triệu tham số, chạy trên CPU trong khoảng 30 ms; tổ hợp có mô hình đề xuất đạt Macro-F1 95,4%. Bốn câu hỏi nghiên cứu được trả lời: mô hình đồ thị vượt mốc 1,5 điểm (CH1); bỏ điểm chân (CH2); MultiRate giảm 25% lỗi ở các cặp khó (CH3); với ngưỡng *τ* = 0,7 hệ thống đúng 87–91% khi trả lời trên video khác nguồn (CH4).

### 1. Tính mới

- Nhận diện ký hiệu **cấp từ** cho tiếng Việt từ cả thân và hai bàn tay, chỉ bằng webcam, đi đến sản phẩm chạy thời gian thực.
- **So sánh có hệ thống** 7 họ mô hình trên cùng quy trình, có khoảng tin cậy và đánh giá trên video khác nguồn.
- **Đo định lượng** mức suy giảm khác nguồn, vai trò của điểm chân và tỷ lệ mất bàn tay khi tay gần mặt.

### 2. Tính sáng tạo

- Đề xuất **MultiRate-Attn-STGCN** (ba tốc độ, gộp bằng attention) và **AnchorGCN** (vị trí tay so với 8 mốc trên mặt, cổ, vai), mỗi đề xuất nhắm vào một loại lỗi cụ thể và được kiểm chứng ở đúng loại lỗi đó.
- Cờ hợp lệ cho từng điểm để xử lý điểm bị mất một cách tường minh; bộ tách ký hiệu thời gian thực cho luồng webcam.
- Giải thích lỗi của mô hình bằng cách đối chiếu ma trận nhầm lẫn với video và quỹ đạo tay thật.
- Huấn luyện phân tán trên nhiều tài khoản GPU miễn phí, huấn luyện tiếp từ checkpoint.

### 3. Khả năng áp dụng của sản phẩm

Sản phẩm chạy trên máy tính có webcam, dùng được ở quầy dịch vụ công, bệnh viện, ngân hàng, trường chuyên biệt cho các trao đổi ngắn, và hỗ trợ người nghe học ký hiệu. Cấu hình mặc định là **CTR-GCN với ngưỡng τ = 0,7 và 5 từ gợi ý**; khi máy đủ mạnh, dùng tổ hợp 4 mô hình để giảm chấp nhận nhầm. Với tình huống quan trọng như y tế, pháp lý, phiên dịch viên vẫn là lựa chọn đúng.

### 4. Hướng nghiên cứu phát triển

- Tách tập kiểm tra theo người ký; tăng cường dữ liệu mô phỏng webcam và tiền huấn luyện tự giám sát [14] để giảm suy giảm khác nguồn.
- Bổ sung điểm chi tiết trên mặt, môi và bộ tìm bàn tay tốt hơn khi tay gần mặt.
- Thử nghiệm cùng người Điếc [4], mở rộng từ vựng và hướng tới dịch câu liên tục.

## TÀI LIỆU THAM KHẢO

[1] World Health Organization. *WHO: 1 in 4 people projected to have hearing problems by 2050*. 2021.

[2] Cục Thống kê, Bộ Tài chính. *Thông cáo báo chí về kết quả Điều tra người khuyết tật năm 2023*. 2024.

[3] World Bank. *How Vietnam Opened New Doors for Deaf Children*. 2022.

[4] D. Bragg et al. "Sign Language Recognition, Generation, and Translation: An Interdisciplinary Perspective." ASSETS, 2019.

[5] D. Li, C. Rodriguez Opazo, X. Yu, H. Li. "Word-level Deep Sign Language Recognition from Video: A New Large-scale Dataset and Methods Comparison." WACV, 2020.

[6] S. Jiang et al. "Skeleton Aware Multi-modal Sign Language Recognition." CVPR Workshops, 2021.

[7] S. Yan, Y. Xiong, D. Lin. "Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition." AAAI, 2018.

[8] Y. Chen et al. "Channel-Wise Topology Refinement Graph Convolution for Skeleton-Based Action Recognition." ICCV, 2021.

[9] Y. Abu Farha, J. Gall. "MS-TCN: Multi-Stage Temporal Convolutional Network for Action Segmentation." CVPR, 2019.

[10] F. Zhang et al. "MediaPipe Hands: On-device Real-time Hand Tracking." 2020.

[11] V. Bazarevsky et al. "BlazePose: On-device Real-time Body Pose Tracking." CVPR Workshops, 2020.

[12] L. Shi et al. "Skeleton-Based Action Recognition with Multi-Stream Adaptive Graph Convolutional Networks." IEEE TIP, 2020.

[13] T. Dang, I. A. Bessmertny. "ViSL One-shot: generating Vietnamese sign language data set." Sci. Tech. J. Inf. Technol. Mech. Opt., 2024.

[14] P. Selvaraj et al. "OpenHands: Making Sign Language Recognition Accessible with Pose-based Pretrained Models across Languages." ACL, 2022.

[15] M.-H. Ha et al. "Deep Learning Based Graph Convolutional Network Using Hand Skeletal Points For Vietnamese Sign Language Classification." IJEEE, 22(1), 2026.

[16] N. S. Dinh et al. "Sign Language Recognition: A Large-Scale Multi-View Dataset and Comprehensive Evaluation." WACV, 2025.

[17] Lakeserl. *SignConnect: Vietnamese Sign Language Dataset* (video từ QIPEDC), Hugging Face.

[18] T. Nguyen Quoc et al. "VSL400: A Multi-view Dataset for Vietnamese Word-Level Sign Language Recognition." Preprint, Authorea.

[19] T. Nguyen Quoc et al. *A Multi-view Dataset for Vietnamese Word-Level Sign Language Recognition* [Data set]. Zenodo, 2026.

[20] L. Shi et al. "Two-Stream Adaptive Graph Convolutional Networks for Skeleton-Based Action Recognition." CVPR, 2019.

[21] M. Boháček, M. Hrúz. "Sign Pose-Based Transformer for Word-Level Sign Language Recognition." WACV Workshops, 2022.

[22] C. Feichtenhofer et al. "SlowFast Networks for Video Recognition." ICCV, 2019.

[23] C. Guo et al. "On Calibration of Modern Neural Networks." ICML, 2017.

## PHỤ LỤC

Phụ lục A (tệp riêng, kèm đường dẫn đầy đủ của tài liệu tham khảo) gồm: A.1 Kiến thức nền; A.2 Dữ liệu và tiền xử lý; A.3 Thiết kế mô hình, huấn luyện và tách ký hiệu; A.4 Triển khai thực nghiệm; A.5 Kết quả cùng miền đầy đủ; A.6 Vai trò của điểm chân; A.7 Phân tích các cặp dễ nhầm; A.8 Những trường hợp nhận diện đúng; A.9 Tổ hợp mô hình; A.10 Khả năng tổng quát khác nguồn; A.11 Độ tin cậy và ngưỡng từ chối; A.12 Hiệu năng triển khai; A.13 Mô hình đề xuất ở trường hợp mục tiêu; A.14 Hình ảnh minh hoạ và danh sách từ; A.15 Mã nguồn và số liệu gốc.
