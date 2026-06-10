import os
import torch
import torchvision
import tarfile
from torchvision.datasets.utils import download_url
from torch.utils.data import random_split
from torchvision.datasets import ImageFolder
from torchvision.transforms import ToTensor,ToPILImage
from torchvision.utils import make_grid
from torch.utils.data.dataloader import DataLoader
from torchvision.utils import make_grid
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import torch.optim as optim
#import pandas as pd
import torchvision.transforms as transforms
import time
ruta_datos = './data'

random_seed=42
batch_size = 128

torch.manual_seed(random_seed)

transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4, padding_mode='reflect'), # Mueve la imagen
    transforms.RandomHorizontalFlip(), # Espejo horizontal
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2470, 0.2435, 0.2616))
])

trainset = torchvision.datasets.CIFAR10(
    root=ruta_datos,
    train=True,
    download=True,
    transform=transform
)

trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)

val_size = 5000
train_size = len(trainset) - val_size
train_ds, val_ds = random_split(trainset,[train_size, val_size],generator=torch.manual_seed(random_seed))

def get_default_device(partition_id=0):
    """Pick GPU if available, else MPS, else CPU.
    With multiple CUDA GPUs, assigns one per partition_id."""
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        gpu_index = partition_id % num_gpus
        return torch.device(f"cuda:{gpu_index}")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def to_device(data, device):
    """Move tensor(s) to chosen device"""
    if isinstance(data, (list, tuple)):
        return [to_device(x, device) for x in data]

    if device.type == "mps":
        # Copia síncrona en MPS (evita corrupción)
        return data.to(device)
    else:
        return data.to(device, non_blocking=True)


class DeviceDataLoader():
    """Wrap a dataloader to move data to a device"""
    def __init__(self, dl, device):
        self.dl = dl
        self.device = device

    def __iter__(self):
        """Yield a batch of data after moving it to device"""
        for b in self.dl:
            yield to_device(b, self.device)

    def __len__(self):
        """Number of batches"""
        return len(self.dl)
   
   
class ImageClassificationBase(nn.Module):
    def __init__(self):
        super().__init__()

    def training_step(self, batch):
        # cargamos las imágenes y etiquetas
        images, labels = batch
        # forward en las clases derivadas
        out = self(images)
        # cross entroopy
        loss = F.cross_entropy(out, labels)
        # error
        return loss

    def validation_step(self, batch):
        images, labels = batch
        out = self(images)
        loss = F.cross_entropy(out, labels)
        # exactitud
        preds = out.argmax(dim=1)
        acc = (preds == labels).float().mean()
        return {'val_loss': loss.detach(), 'val_acc': acc, 'batch_size': len(images)}

    def validation_epoch_end(self, outputs):
        batch_losses = [x['val_loss'] * x['batch_size'] for x in outputs]
        batch_accs = [x['val_acc'] * x['batch_size'] for x in outputs]
        total_size = sum([x['batch_size'] for x in outputs])

        epoch_loss = torch.stack(batch_losses).sum() / total_size
        epoch_acc = torch.stack(batch_accs).sum() / total_size

        return {'val_loss': epoch_loss.item(), 'val_acc': epoch_acc.item()}

    def epoch_end(self,epoch,result):
        print("Epoch [{}], Learning Rate:{:.6f} train_loss: {:.4f}, val_loss: {:.4f}, val_acc: {:.4f} | Throughput: {:.2f} images/sec".format(
              epoch,result['lr'], result['train_loss'], result['val_loss'], result['val_acc'], result['throughput']))


class Cifar10CnnModel(ImageClassificationBase):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # output: 64 x 16 x 16

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.MaxPool2d(2, 2), # output: 128 x 8 x 8

            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # output: 256 x 4 x 4

            nn.Flatten(),
            nn.Linear(256*4*4, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 10))

    def forward(self, xb):
        return self.network(xb)

#In this mode, the result of every computation will have requires_grad=False, even when the inputs have requires_grad=True.
@torch.no_grad()
def evaluate(model, val_loader):
    model.eval() # Setting model to evaluation mode, the model can adjust its behavior regarding some operations, like Dropout.
    outputs = [model.validation_step(batch) for batch in val_loader]
    return model.validation_epoch_end(outputs)

def fit(epochs, lr, model, train_loader, val_loader, opt_func=optim.SGD):
    history=[]
    optimizer= opt_func(model.parameters(),lr) # model paramters w.r.t calculate derivative of loss
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=3)
    for epoch in range(epochs):
        # Training phase
        model.train() # Setting model to training mode
        train_losses=[]
        start_time = time.time() # <--- Inicio del cronómetro
        for batch in train_loader:
            loss= model.training_step(batch)
            train_losses.append(loss.detach())
            loss.backward() #compute  gradients
            optimizer.step()
            optimizer.zero_grad() # zero the gradients

        # Cálculos de rendimiento
        end_time = time.time()
        epoch_time = end_time - start_time
        total_images = len(train_loader.dl.dataset) # Total de imágenes en el set
        throughput = total_images / epoch_time # Imágenes por segundo
        
        #Validation phase
        result= evaluate(model,val_loader)
        # Extraer LR actual
        result['lr'] = optimizer.param_groups[0]['lr']
        result['train_loss'] = torch.stack(train_losses).mean().item()
        result['throughput'] = throughput
        scheduler.step(result['val_loss'])
        model.epoch_end(epoch, result)
        history.append(result)
    return history

def plot_accuracies(history):
    accuracies=[x['val_acc'] for x in history]
    plt.plot(accuracies,'-x')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Accuracy vs No of epochs')

def plot_losses(history):
    train_losses = [x.get('train_loss') for x in history]
    val_losses = [x['val_loss'] for x in history]
    plt.plot(train_losses, '-bx')
    plt.plot(val_losses, '-rx')
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.legend(['Training', 'Validation'])
    plt.title('Loss vs. No. of epochs')

def save_history_feather(history, filename="training_history.feather"):
    # Convertimos la lista de diccionarios a un DataFrame de Pandas
    df = pd.DataFrame(history)
    # Guardamos en formato feather
    df.to_feather(filename)
    print(f"Historial guardado en {filename}")

def plot_history(filename="training_history.feather"):
    df = pd.read_feather(filename)
    
    fig, ax1 = plt.subplots()

    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss', color='tab:red')
    ax1.plot(df.index, df['train_loss'], label='Train Loss', color='tab:red', linestyle='--')
    ax1.plot(df.index, df['val_loss'], label='Val Loss', color='tab:red')
    
    ax2 = ax1.twinx()
    ax2.set_ylabel('Accuracy', color='tab:blue')
    ax2.plot(df.index, df['val_acc'], label='Val Acc', color='tab:blue')
    
    plt.title('Historial de Entrenamiento')
    plt.show()


if __name__ == '__main__':
    import warnings
    warnings.filterwarnings("ignore", category=np.exceptions.VisibleDeprecationWarning)
    device = get_default_device()
    print(f"Usando dispositivo: {device}")

    batch_size = 256  # Aumentado para mejor rendimiento en MPS
   
    # Nota: pin_memory=False porque en MPS no hay ganancia
    train_dl_raw = DataLoader(train_ds, batch_size, shuffle=True,
                              num_workers=0, pin_memory=False)
    val_dl_raw = DataLoader(val_ds, batch_size, num_workers=0, pin_memory=False)
   
    # Envolvemos para que los datos se muevan a la GPU automáticamente
    train_dl = DeviceDataLoader(train_dl_raw, device)
    val_dl = DeviceDataLoader(val_dl_raw, device)

    # 3. Modelo al dispositivo
    model = to_device(Cifar10CnnModel(), device) 

    xb, yb = next(iter(train_dl))
    print("xb:", xb.shape, xb.dtype, xb.device, xb.min().item(), xb.max().item())
    print("yb:", yb.shape, yb.dtype, yb.device, yb.min().item(), yb.max().item(), yb.unique()[:10])

    print("Modelo en:", next(model.parameters()).device)

    # 4. Entrenamiento
    num_epochs = 35
    opt_func = optim.Adam
    lr = 0.001

    history = fit(num_epochs, lr, model, train_dl, val_dl, opt_func)
    
    from safetensors.torch import save_file
    # Suponiendo que 'model' es tu red entrenada al 85%
    tensors = model.state_dict()
    save_file(tensors, "cifar10_model.safetensors")
    print("Pesos exportados con éxito.")

    #save_history_feather(history)
    # Para leer de Feather
    #df_cargado = pd.read_feather("training_history.feather")
    #print(df_cargado.head())
    
    #plt.figure(figsize=(10,6))
    #plot_accuracies(history)
    #plt.show()
    #plt.figure(figsize=(10,6))
    #plot_losses(history)
    #plt.show()

    #plot_history("training_history.feather")
