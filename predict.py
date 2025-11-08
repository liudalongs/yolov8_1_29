from  ultralytics import YOLO
#加载训练好的模型最佳权重，任务是检测
yolo=YOLO("runs/detect/train0712100/weights/best.pt",task="detect")
#加载图片，进行预测，结果进行保存
result=yolo(source="ultralytics/assets/bird.png",show=True,save=True)#conf=0.05，保存当前结果 conf越低，灵敏度越高，框就越多

#result=yolo(source="screen") #对当前屏幕进行检测
#result=yolo(source=0)#打开当前设备对摄像头内容进行检测