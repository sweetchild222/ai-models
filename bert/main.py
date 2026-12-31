#torch version : 2.0.0+cu118
import torch
from torch.utils.data import DataLoader

from model.bert import BERT
from bert_dataset import BERTDataset

device = "cuda" if torch.cuda.is_available() else "cpu"

def load_dataset():

    file_path = 'small.csv'

    dataset = BERTDataset(file_path, seq_len=30)

    print('-----------------------')
    print('file: ', file_path)
    print('vocab size: ', dataset.vocab_size())
    print('dateset length: ', len(dataset))
    print('-----------------------')

    return dataset


def create_model(vocab_size):

    bert = BERT(vocab_size=vocab_size, embed_size=256, encoder_count=2, attention_head_count=4)

    return bert


def forward(model, x, segment, next_type_target, mask_target, pad_index):

    next_type_loss_layer = torch.nn.NLLLoss()
    mask_loss_layer = torch.nn.NLLLoss(ignore_index=pad_index)

    mask = (x != pad_index).unsqueeze(1).repeat(1, x.size(1), 1).unsqueeze(1)
    
    next_type_predic, mask_predic = model.forward(x, segment, mask)
    
    next_type_loss = next_type_loss_layer.forward(next_type_predic, next_type_target)
    
    mask_loss = mask_loss_layer.forward(mask_predic.transpose(1, 2), mask_target)

    return next_type_predic, mask_predic, next_type_loss, mask_loss


def backward(optimizer, loss):

    optimizer.zero_grad()

    loss.backward()
    
    optimizer.step()


def print_sentence(dataset, word_input, next_type_target, next_type_predic, mask_target, mask_predic, mask_filter):

    print()
    print('word input tensor: ', word_input.tolist())
    print('word input sentence: ', dataset.sentence(word_input))
    print()
    
    print('next type target: ', next_type_target.item(), '(' + dataset.next_type_label(next_type_target.item()) +')')
    print('next type predic: ', next_type_predic.item(), '(' + dataset.next_type_label(next_type_predic.item()) +')')
    print()
    
    print('mask target tensor: ', mask_target.tolist())
    print('mask target sentence: ', dataset.sentence(mask_target))
    print()

    filterd_predic = mask_predic.tolist()
    
    for i, filter in enumerate(mask_filter):
        if filter == False:
            filterd_predic[i] = dataset.pad_index

    print('mask predic tensor: ', filterd_predic)
    print('mask predic sentence: ', dataset.sentence(filterd_predic))
    print()


def create_data_loader(dataset):

    return DataLoader(dataset, batch_size=512, shuffle=True, num_workers=5)


def create_optimizer(parameters):

    return torch.optim.AdamW(parameters, lr=1e-4, betas=(0.9, 0.999), weight_decay=0.1)


def train(model, dataset, data_loader, optimizer):

    model.train()

    epochs = 6000

    for epoch in range(epochs):

        next_type_correct = 0
        next_type_total = 0
        next_type_loss_total = 0	    
        mask_correct = 0
        mask_total = 0
        mask_loss_total = 0	    

        for i, (word_input, segment_input, next_type_target, mask_target) in enumerate(data_loader):

            word_input = word_input.to(device)
            segment_input = segment_input.to(device)
            next_type_target = next_type_target.to(device)
            mask_target = mask_target.to(device)

            next_type_predic, mask_predic, next_type_loss, mask_loss = forward(model, word_input, segment_input, next_type_target, mask_target, dataset.pad_index)

            backward(optimizer, (next_type_loss + mask_loss))

            mask_loss_total += mask_loss
            mask_filter = (mask_target != dataset.pad_index)
            mask_predic = mask_predic.argmax(dim=-1)
            mask_correct += mask_predic[mask_filter].eq(mask_target[mask_filter]).sum().item()
            mask_total += torch.sum(mask_filter == True).item()

            next_type_loss_total += next_type_loss
            next_type_predic = next_type_predic.argmax(dim=-1)
            next_type_correct += next_type_predic.eq(next_type_target).sum().item()
            next_type_total += next_type_predic.shape[0]

            if len(data_loader) == (i + 1) and epoch % 99 == 0:
                print_sentence(dataset, word_input[0], next_type_target[0], next_type_predic[0], mask_target[0], mask_predic[0], mask_filter[0])

        print("epoch="  + str(epoch + 1) + "/" + str(epochs) + ", "
            "next_type_correct=" + str(next_type_correct) + "/" + str(next_type_total) + "(" + str(next_type_correct * 100 // next_type_total) + "%), "
            "next_type_loss=" + str(next_type_loss_total.item() / (i + 1)) + ", "
            "mask_correct=" + str(mask_correct) + "/" + str(mask_total) + "(" + str(mask_correct * 100 // mask_total) + "%), "
            "mask_loss=" + str(mask_loss_total.item() / (i + 1)))


def main():

    dataset = load_dataset()

    model = create_model(dataset.vocab_size())
    model.to(device)

    data_loader = create_data_loader(dataset)
    optimizer = create_optimizer(model.parameters())

    train(model, dataset, data_loader, optimizer)


main()
