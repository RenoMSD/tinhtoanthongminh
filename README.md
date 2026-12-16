# 🌸 Iris SVM — Nhận diện hoa Iris từ số đo

Ứng dụng web của đề tài **"Support Vector Machines for Iris Dataset Classification"**.
Người dùng gửi ảnh bông hoa (không bắt buộc) và nhập 4 số đo; mô hình SVM dự đoán loài
*Iris setosa / versicolor / virginica*, giải thích kết quả và xuất phiếu nhận diện.

## Tính năng
1. **Ảnh hồ sơ mẫu**: tải ảnh lên hoặc dùng ảnh mẫu. Tùy chọn *đo giúp từ ảnh*
   (đài hoa + cánh hoa tách rời, đặt trên giấy trắng cạnh thẻ ATM/CCCD).
2. **Nhập số đo** có hình hướng dẫn phân biệt đài hoa / cánh hoa, chọn đơn vị cm/mm.
3. **Kiểm tra đầu vào**: phát hiện nhập đảo đài ↔ cánh (có nút đổi lại), nghi nhập mm, số đo ngoài khoảng Iris.
4. **Kết quả**: loài + độ tin cậy kèm **ảnh hoa thật** của loài để đối chiếu (thêm ảnh loài thứ 2 khi gần ranh giới).
5. **Giải thích**: vị trí mẫu trên biên quyết định SVM (mặt phẳng cánh hoa / đài hoa) và 5 mẫu Fisher gần nhất.
6. **Phiếu nhận diện** (HTML, in ra PDF) gồm ảnh + số đo + kết quả; lịch sử phiên xuất CSV.

> Mô hình chỉ dùng 4 số đo; ảnh không tham gia dự đoán. Mô hình chỉ biết 3 loài Iris trên.

## Mô hình
- `Pipeline(StandardScaler → SVC(kernel="linear", C=100, probability=True))`
- Huấn luyện trên 105 mẫu (70%, chia phân tầng, `random_state=42`) của bộ Iris — Fisher (1936), bản `sklearn.datasets.load_iris`.
- File: `models/svm_iris_linear.joblib`. Nếu không tải được (khác phiên bản scikit-learn), app tự huấn luyện lại
  với đúng cấu hình trên — kết quả giống hệt.

## Chạy trên máy
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Đưa lên GitHub
```bash
git init
git add .
git commit -m "Iris SVM web app"
git branch -M main
git remote add origin https://github.com/<tai-khoan>/<ten-repo>.git
git push -u origin main
```

## Chạy trực tiếp trên GitHub Pages (không cần máy chủ)
`index.html` dùng [stlite](https://github.com/whitphx/stlite) để chạy `app.py` ngay trong trình duyệt
(Python biên dịch sang WebAssembly qua Pyodide). GitHub Pages chỉ cần phục vụ file tĩnh.

1. Repo trên GitHub → **Settings → Pages**.
2. **Source:** *Deploy from a branch* → Branch **`main`**, thư mục **`/ (root)`** → **Save**.
3. Sau 1–2 phút, app chạy tại `https://<tai-khoan>.github.io/<ten-repo>/`.

Lưu ý: lần mở đầu tiên mất khoảng 20–60 giây để tải Python và thư viện vào trình duyệt.
Trong trình duyệt, scikit-learn khác phiên bản nên app tự huấn luyện lại model (kết quả giống hệt).
Ảnh người dùng không rời khỏi máy họ vì mọi xử lý diễn ra trong trình duyệt.

## Deploy lên Streamlit Community Cloud (miễn phí)
1. Vào https://share.streamlit.io, đăng nhập bằng GitHub.
2. **Create app** → chọn repo, nhánh `main`, file chính `app.py`.
3. **Advanced settings** → chọn **Python 3.13** (trùng phiên bản đã huấn luyện model).
4. **Deploy**. Sau vài phút sẽ có đường link dạng `https://<ten-app>.streamlit.app`.

## Cấu trúc
```text
iris_web_app/
├── app.py                  # Toàn bộ ứng dụng (1 file)
├── index.html              # Chạy app.py trong trình duyệt (GitHub Pages)
├── models/svm_iris_linear.joblib
├── ref_images/             # Ảnh hoa thật 3 loài (Wikimedia Commons) để đối chiếu kết quả
├── samples/                # Ảnh mẫu thử đo tự động
├── test_data/
│   ├── bo_du_lieu_thu_iris.xlsx  # 12 mẫu: ảnh thật + 4 số đo + kết quả mong đợi; kịch bản kiểm thử; nguồn ảnh
│   ├── anh_that/           # 12 ảnh hoa thật (Wikimedia Commons)
│   └── anh_do_tu_dong/     # 12 ảnh vẽ cùng tên để thử 'Đo giúp từ ảnh'
├── requirements.txt        # Phiên bản thư viện đã ghim
├── .streamlit/config.toml  # Giới hạn upload 10 MB, màu giao diện
└── .gitignore
```

## Nguồn ảnh hoa thật (`ref_images/`)
| Loài | Tác giả | Giấy phép | Nguồn |
|---|---|---|---|
| *Iris setosa* | Денис Анисимов (Denis Anisimov) | Public domain | [Irissetosa1.jpg](https://commons.wikimedia.org/wiki/File:Irissetosa1.jpg) |
| *Iris versicolor* | Danielle Langlois | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0) | [Iris_versicolor_3.jpg](https://commons.wikimedia.org/wiki/File:Iris_versicolor_3.jpg) |
| *Iris virginica* | C T Johansson | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) | [IMG_7911-Iris_virginica.jpg](https://commons.wikimedia.org/wiki/File:IMG_7911-Iris_virginica.jpg) |

Ảnh được thu nhỏ (960 px) và nén lại, không chỉnh sửa nội dung.

## Bộ dữ liệu thử (`test_data/`)
Ảnh thật trong `anh_that/` lấy từ Wikimedia Commons; tác giả, giấy phép và link từng ảnh nằm ở sheet **Nguon anh**
của `bo_du_lieu_thu_iris.xlsx`. Ảnh trên mạng không kèm số đo nên mỗi ảnh được ghép với số đo của một mẫu thật
cùng loài trong bộ Fisher — không phải số đo của đúng bông hoa trong ảnh.
