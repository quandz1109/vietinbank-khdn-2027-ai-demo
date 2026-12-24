# Hướng dẫn Chạy Bản Demo Ứng dụng AI (Streamlit)

## 1. Yêu cầu môi trường
- Python 3.10+ (đã cài sẵn các thư viện trong `requirements.txt`).
- Nếu chạy trên máy mới, cài thư viện bằng lệnh:
  ```bash
  pip install -r requirements.txt
  ```

## 2. Cách mở ứng dụng trên trình duyệt
- **Cách 1 (Nhanh nhất trên Windows):** Nhấp đúp vào file `run_demo.bat`.
- **Cách 2 (Dùng dòng lệnh):** Mở Terminal/PowerShell tại thư mục `04_AI_Demo_Streamlit` và chạy:
  ```bash
  streamlit run app.py
  ```
- Trình duyệt sẽ tự động mở tại địa chỉ `http://localhost:8501`.

## 3. Kịch bản Demo 2 phút trước Ban Giám khảo
1. **Tab 1 (Lập kế hoạch & What-If):** Chọn kịch bản *Cơ sở (Đề xuất)*, sau đó kéo thanh trượt *Tỷ trọng CASA* hoặc *Tăng trưởng SME* để chứng minh khả năng giả lập tác động tức thì lên NII, LNTT và RAROC.
2. **Tab 2 (Phân bổ 155 Chi nhánh):** Giới thiệu biểu đồ *Phân cụm AI K-Means* và thay đổi trọng số ở thanh bên trái (`w1..w4`) hoặc `Ngưỡng NPL khóa room` để chứng minh hệ thống phân bổ lại chỉ tiêu 155 chi nhánh theo thời gian thực.
3. **Tab 3 (Radar Cảnh báo sớm 6T/2027):** Chỉ vào nhóm điểm **ĐỎ** trên biểu đồ và **Biểu đồ Waterfall bóc tách biến động NII** (*Volume vs Rate/Mix*).
4. **Tab 4 (Trợ lý AI Copilot):** Bấm nhanh 1–2 nút gợi ý (*Top 5 CN cảnh báo ĐỎ* hoặc *Hụt CASA & TT 50/2026*) để thấy AI trích xuất số liệu chuẩn xác và sinh gói hành động gắn sản phẩm VietinBank (`eFAST`, `SCF`, `Green UP`, `FX/L/C`).
