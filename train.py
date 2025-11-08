from  ultralytics import YOLO

# #加载一个预训练模型配置文件
# model=YOLO("ultralytics/cfg/models/v8/voc07yolov8.yaml")
#
# #加载预训练模型权重
# model=YOLO("yolov8n.pt") #绝对路径，相对路径都可以
#
# #开始训练模型，用voc07yolo.yaml数据集配置文件
# results=model.train(data="voc07yolo.yaml",epochs=1,workers=0,batch=4)

#验证集进行验证,其实不需要自己写验证集代码，上面训练集代码后会自动帮你验证的，结果会自动保存的
#results=model.val()

#中断后重新训练

#results=model.train(resume=True)

if __name__ == '__main__':
    model = YOLO('ultralytics/cfg/models/v8/yolov8.yaml')
    # model.load('yolo11n.pt') # loading pretrain weights
    model.train(data='VisDrone2019yolo.yaml',
                cache=False,
                imgsz=640,
                epochs=1,
                batch=4,
                close_mosaic=0,
                workers=4, # Windows下出现莫名其妙卡主的情况可以尝试把workers设置为0
                # device='0',
                optimizer='SGD', # using SGD
                # patience=0, # set 0 to close earlystop.
                # resume=True, # 断点续训,YOLO初始化时选择last.pt
                # amp=False, # close amp
                # fraction=0.2,
                project='runs/train',
                name='exp',
                )