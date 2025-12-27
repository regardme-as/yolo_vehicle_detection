# main.py
import sys
import cv2
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QPushButton, QLabel,
    QVBoxLayout, QWidget, QFileDialog, QHBoxLayout
)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt, QTimer
from ultralytics import YOLO

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🚗 车辆检测软件 - YOLOv8 + PyQt5")
        # 关键：设置窗口大小固定（不能调整）
        self.setFixedSize(900, 600)  # 900x600 是固定大小

        # 其他初始化代码保持不变...
        self.cap = None
        self.model = YOLO('yolov8n.pt')
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.setup_ui()

    def setup_ui(self):
        # 主布局
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)

        # 标题
        title_label = QLabel("🎥 视频车辆检测系统")
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("font-size: 18px; font-weight: bold;")
        layout.addWidget(title_label)

        # 视频显示区域
        self.video_label = QLabel("点击【打开视频】加载视频")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background-color: #f0f0f0; border: 1px solid #ccc;")
        layout.addWidget(self.video_label, 1)

        # 控制按钮
        button_layout = QHBoxLayout()
        self.open_btn = QPushButton("📁 打开视频")
        self.start_btn = QPushButton("▶️ 开始检测")
        self.stop_btn = QPushButton("⏹️ 停止")

        self.open_btn.clicked.connect(self.open_video)
        self.start_btn.clicked.connect(self.start_detection)
        self.stop_btn.clicked.connect(self.stop_detection)

        button_layout.addWidget(self.open_btn)
        button_layout.addWidget(self.start_btn)
        button_layout.addWidget(self.stop_btn)
        layout.addLayout(button_layout)

    def open_video(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择视频文件", "", "Video Files (*.mp4 *.avi *.mov)"
        )
        if file_path:
            self.cap = cv2.VideoCapture(file_path)
            if not self.cap.isOpened():
                print("❌ 无法打开视频")
                return
            self.statusBar().showMessage(f"已加载视频: {file_path}")
            self.start_btn.setEnabled(True)

    def start_detection(self):
        if self.cap is None:
            self.statusBar().showMessage("⚠️ 请先打开视频")
            return
        self.timer.start(30)  # 每 30ms 检查一帧
        self.statusBar().showMessage("正在检测...")

    def stop_detection(self):
        self.timer.stop()
        if self.cap:
            self.cap.release()
        self.video_label.setText("点击【打开视频】加载视频")
        self.statusBar().showMessage("已停止")

    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            self.timer.stop()
            self.statusBar().showMessage("视频播放结束")
            return

        # 使用 YOLO 检测
        results = self.model(frame)
        annotated_frame = results[0].plot()  # 返回带标注的图像

        # 转换为 QImage 显示
        h, w, ch = annotated_frame.shape
        bytes_per_line = ch * w
        qt_img = QImage(annotated_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img)

        # 显示在 label 上
        scaled_pixmap = pixmap.scaled(self.video_label.size(), Qt.KeepAspectRatio)
        self.video_label.setPixmap(scaled_pixmap)

    def closeEvent(self, event):
        self.stop_detection()
        event.accept()


# 启动应用
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())