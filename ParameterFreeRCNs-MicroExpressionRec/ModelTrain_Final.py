import os, sys, datetime, time, random, argparse, copy

import torch
import torch.optim as optim
import torch.nn as nn
import torchvision
from torchvision import transforms

from Datasets import MEGC2019_SI as MEGC2019
import MeNets, LossFunctions
import Metrics as metrics

def arg_process():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataversion', type=int, default=66, help='the version of input data')
    parser.add_argument('--epochs', type=int, default=100, help='the number of training epochs')
    parser.add_argument('--gpuid', default='cuda:0', help='the gpu index for training')
    parser.add_argument('--learningrate', type=float, default=0.0005, help='the learning rate for training')
    parser.add_argument('--modelname', default='rcn_a', help='the model architecture')
    parser.add_argument('--modelversion', type=int, default=3, help='the version of created model')
    parser.add_argument('--batchsize', type=int, default=64, help='the batch size for training')
    parser.add_argument('--featuremap', type=int, default=64, help='the feature map size')
    parser.add_argument('--poolsize', type=int, default=7, help='the average pooling size')
    parser.add_argument('--lossfunction', default='crossentropy', help='the loss functions')
    args = parser.parse_args()
    return args

def train_model(model, dataloaders, criterion, optimizer, device='cpu', num_epochs=25):
    since = time.time()
    best_acc = 0.0
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    for epoch in range(num_epochs):
        print('\tEpoch {}/{}'.format(epoch, num_epochs - 1))
        print('\t'+'-' * 10)
        model.train()
        running_loss = 0.0
        running_corrects = 0
        for j, samples in enumerate(dataloaders):
            inputs, class_labels = samples["data"], samples["class_label"]
            inputs = torch.FloatTensor(inputs).to(device)
            class_labels = class_labels.to(device)
            optimizer.zero_grad()
            output_class = model(inputs)
            loss = criterion(output_class, class_labels)
            loss.backward()
            optimizer.step()
            _, predicted = torch.max(output_class.data,1)
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(predicted == class_labels)

        epoch_loss = running_loss / len(dataloaders.dataset)
        epoch_acc = running_corrects.double() / len(dataloaders.dataset)
        print('\t{} Loss: {:.4f} Acc: {:.4f}'.format('Train', epoch_loss, epoch_acc))

    time_elapsed = time.time() - since
    print('\tTraining complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))

    return model

def test_model(model, dataloaders, device):

    model.eval()
    num_samples = len(dataloaders.dataset)
    predVec = torch.zeros(num_samples)
    labelVec = torch.zeros(num_samples)
    start_idx = 0
    end_idx = 0
    for j, samples in enumerate(dataloaders):
        inputs, class_labels = samples['data'], samples['class_label']
        inputs = torch.FloatTensor(inputs).to(device)
        end_idx = start_idx + inputs.shape[0]
        output_class = model(inputs)
        _, predicted = torch.max(output_class.data, 1)
        predVec[start_idx:end_idx] = predicted
        labelVec[start_idx:end_idx] = class_labels
        start_idx += inputs.shape[0]
    return predVec, labelVec

def main():
    print('PyTorch Version: ', torch.__version__)
    print('Torchvision Version: ', torchvision.__version__)
    now = datetime.datetime.now()
    random.seed(1)
    torch.manual_seed(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    args = arg_process()
    runFileName = sys.argv[0].split('.')[0]
    version = args.dataversion
    gpuid = args.gpuid
    model_name = args.modelname
    num_epochs = args.epochs
    lr = args.learningrate
    batch_size = args.batchsize
    model_version = args.modelversion
    feature_map = args.featuremap
    loss_function = args.lossfunction
    pool_size = args.poolsize
    classes = 3

    logPath = os.path.join('result', runFileName + '_log_' + 'v{}'.format(args.dataversion) + '.txt')
    data_transforms = transforms.Compose([
            transforms.ToTensor()
        ])
    device = torch.device(gpuid if torch.cuda.is_available() else 'cpu')
    verFolder = 'v_{}'.format(version)
    filePath = os.path.join('data', 'MEGC2019', verFolder, 'video442subName.txt')
    subjects = []
    with open(filePath, 'r') as f:
        for textline in f:
            texts = textline.strip('\n')
            subjects.append(texts)
    preds_db = {}
    preds_db['casme2'] = torch.tensor([])
    preds_db['smic'] = torch.tensor([])
    preds_db['samm'] = torch.tensor([])
    preds_db['all'] = torch.tensor([])
    labels_db = {}
    labels_db['casme2'] = torch.tensor([])
    labels_db['smic'] = torch.tensor([])
    labels_db['samm'] = torch.tensor([])
    labels_db['all'] = torch.tensor([])
    log_f = open(logPath,'a')
    log_f.write('{}\n'.format(now))
    log_f.write('-' * 80 + '\n')
    log_f.write('-' * 80 + '\n')
    log_f.write('Results:\n')
    time_s = time.time()
    for subject in subjects:
        print('Subject Name: {}'.format(subject))
        print('---------------------------')
        imgDir = os.path.join('data', 'MEGC2019', verFolder, '{}_train.txt'.format(subject))
        image_db_train = MEGC2019(imgList=imgDir,transform=data_transforms)
        dataloader_train = torch.utils.data.DataLoader(image_db_train, batch_size=batch_size, shuffle=True, num_workers=1)
        print('\tCreating deep model....')
        if model_name == 'rcn_a':
            model_ft = MeNets.RCN_A(num_input=3, featuremaps=feature_map, num_classes=classes, num_layers=1, pool_size=pool_size, model_version=model_version)
        elif model_name == 'rcn_s':
            model_ft = MeNets.RCN_S(num_input=3, featuremaps=feature_map, num_classes=classes, num_layers=1, pool_size=pool_size)
        elif model_name == 'rcn_w':
            model_ft = MeNets.RCN_W(num_input=3, featuremaps=feature_map, num_classes=classes, num_layers=1, pool_size=pool_size)
        elif model_name == 'rcn_p':
            model_ft = MeNets.RCN_P(num_input=3, featuremaps=feature_map, num_classes=classes, num_layers=1, pool_size=pool_size)
        elif model_name == 'rcn_c':
            model_ft = MeNets.RCN_C(num_input=3, featuremaps=feature_map, num_classes=classes, num_layers=1, pool_size=pool_size)
        elif model_name == 'rcn_f':
            model_ft = MeNets.RCN_F(num_input=3, featuremaps=feature_map, num_classes=classes, num_layers=1, pool_size=pool_size)
        params_to_update = model_ft.parameters()
        optimizer_ft = optim.SGD(params_to_update, lr=lr, momentum=0.9)
        if loss_function == 'crossentropy':
            criterion = nn.CrossEntropyLoss()
        elif loss_function == 'focal':
            criterion = LossFunctions.FocalLoss(class_num=classes,device=device)
        elif loss_function == 'balanced':
            criterion = LossFunctions.BalancedLoss(class_num=classes, device=device)
        elif loss_function == 'cosine':
            criterion = LossFunctions.CosineLoss()
        model_ft = model_ft.to(device)
        model_ft = train_model(model_ft, dataloader_train, criterion, optimizer_ft, device, num_epochs=num_epochs)

        imgDir = os.path.join('data', 'MEGC2019', verFolder, '{}_test.txt'.format(subject))
        image_db_test = MEGC2019(imgList=imgDir,transform=data_transforms)
        dataloaders_test = torch.utils.data.DataLoader(image_db_test, batch_size=batch_size, shuffle=False,
                                                       num_workers=1)

        preds, labels = test_model(model_ft, dataloaders_test, device)
        acc = torch.sum(preds == labels).double()/len(preds)
        print('\tSubject {} has the accuracy:{:.4f}\n'.format(subject,acc))
        print('---------------------------\n')
        log_f.write('\tSubject {} has the accuracy:{:.4f}\n'.format(subject,acc))

        preds_db['all'] = torch.cat((preds_db['all'], preds), 0)
        labels_db['all'] = torch.cat((labels_db['all'], labels), 0)
        if subject.find('sub')!= -1:
            preds_db['casme2'] = torch.cat((preds_db['casme2'], preds), 0)
            labels_db['casme2'] = torch.cat((labels_db['casme2'], labels), 0)
        else:
            if subject.find('s')!= -1:
                preds_db['smic'] = torch.cat((preds_db['smic'], preds), 0)
                labels_db['smic'] = torch.cat((labels_db['smic'], labels), 0)
            else:
                preds_db['samm'] = torch.cat((preds_db['samm'], preds), 0)
                labels_db['samm'] = torch.cat((labels_db['samm'], labels), 0)
    time_e = time.time()
    hours, rem = divmod(time_e-time_s,3600)
    miniutes, seconds = divmod(rem,60)
    eval_acc = metrics.accuracy()
    eval_f1 = metrics.f1score()
    acc_w, acc_uw = eval_acc.eval(preds_db['all'], labels_db['all'])
    f1_w, f1_uw = eval_f1.eval(preds_db['all'], labels_db['all'])
    print('\nThe dataset has the UAR and UF1:{:.4f} and {:.4f}'.format(acc_uw, f1_uw))
    log_f.write('\nOverall:\n\tthe UAR and UF1 of all data are {:.4f} and {:.4f}\n'.format(acc_uw, f1_uw))
    if preds_db['casme2'].nelement() != 0:
        acc_w, acc_uw = eval_acc.eval(preds_db['casme2'], labels_db['casme2'])
        f1_w, f1_uw = eval_f1.eval(preds_db['casme2'], labels_db['casme2'])
        print('\nThe casme2 dataset has the UAR and UF1:{:.4f} and {:.4f}'.format(acc_uw, f1_uw))
        log_f.write('\tthe UAR and UF1 of casme2 are {:.4f} and {:.4f}\n'.format(acc_uw, f1_uw))
    if preds_db['smic'].nelement() != 0:
        acc_w, acc_uw = eval_acc.eval(preds_db['smic'], labels_db['smic'])
        f1_w, f1_uw = eval_f1.eval(preds_db['smic'], labels_db['smic'])
        print('\nThe smic dataset has the UAR and UF1:{:.4f} and {:.4f}'.format(acc_uw, f1_uw))
        log_f.write('\tthe UAR and UF1 of smic are {:.4f} and {:.4f}\n'.format(acc_uw, f1_uw))
    if preds_db['samm'].nelement() != 0:
        acc_w, acc_uw = eval_acc.eval(preds_db['samm'], labels_db['samm'])
        f1_w, f1_uw = eval_f1.eval(preds_db['samm'], labels_db['samm'])
        print('\nThe samm dataset has the UAR and UF1:{:.4f} and {:.4f}'.format(acc_uw, f1_uw))
        log_f.write('\tthe UAR and UF1 of samm are {:.4f} and {:.4f}\n'.format(acc_uw, f1_uw))
    print('\tNetname:{}, Dataversion:{}\n\tLearning rate:{}, Epochs:{}, Batchsize:{}.'.format(model_name,version,lr,num_epochs,batch_size))
    print('\tElapsed time: {:0>2}:{:0>2}:{:05.2f}'.format(int(hours),int(miniutes),seconds))
    log_f.write('\nOverall:\n\tthe weighted and unweighted accuracy of all data are {:.4f} and {:.4f}\n'.format(acc_w,acc_uw))
    log_f.write('\nSetting:\tNetname:{}, Dataversion:{}\n\tLearning rate:{}, Epochs:{}, Batchsize:{}.\n'.format(model_name,
                                                                                                        version,
                                                                                                        lr,
                                                                                                        num_epochs,
                                                                                                        batch_size))
    log_f.write('-' * 80 + '\n')
    log_f.write('-' * 80 + '\n')
    log_f.write('\n')
    log_f.close()

if __name__ == '__main__':
    main()
