import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
import time
import pickle

from dataset import MelonDataset, collate_fn
from model import NeuMF

# ==========================================
# 1. 하이퍼파라미터
# ==========================================
DATA_DIR = 'data/'
BATCH_SIZE = 2048
LEARNING_RATE = 0.001  
EPOCHS = 20            
EMBED_DIM = 64
NUM_NEGATIVES = 4      
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def train():
    print(f"Training Device: {DEVICE}")

    # ==========================================
    # 2. 데이터 및 메타 정보 로드
    # ==========================================
    # Song2Vec 매트릭스 로드 
    matrix_path = os.path.join(DATA_DIR, 'song_embed_matrix.npy')
    if not os.path.exists(matrix_path):
        print("Error: song_embed_matrix.npy.")
        return
    song_matrix = np.load(matrix_path)
    num_songs = song_matrix.shape[0]
    
    # ID Maps 로드 (태그, 아티스트, 장르 개수)
    map_path = os.path.join(DATA_DIR, 'id_maps.pkl')
    if not os.path.exists(map_path):
        # 예외처리
        print("Error: id_maps.pkl.")
        # 임시 방편 
        num_tags = 1
        num_artists = 1
        num_genres = 1
    else:
        with open(map_path, 'rb') as f:
            maps = pickle.load(f)
        
        # 0번(Padding) 때문에 +1
        num_tags = len(maps.get('tag', {})) + 1
        num_artists = len(maps.get('artist', {})) + 1
        num_genres = len(maps.get('genre', {})) + 1
    
    print(f"Features: Songs={num_songs}, Tags={num_tags}, Artists={num_artists}, Genres={num_genres}")

    # Dataset & DataLoader
    train_ds = MelonDataset(
        os.path.join(DATA_DIR, 'train_data.json'), 
        num_songs, 
        mode='train', 
        num_negatives=NUM_NEGATIVES
    )
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

    # ==========================================
    # 3. 모델 및 옵티마이저 초기화
    # ==========================================
    model = NeuMF(
        num_items=num_songs, 
        num_tags=num_tags, 
        num_artists=num_artists, 
        num_genres=num_genres, 
        embed_dim=EMBED_DIM, 
        pretrained_weights=song_matrix
    )
    model = model.to(DEVICE)

    criterion = nn.BCELoss()
    # Weight Decay 추가
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    
    # 스케줄러
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5)

    # ==========================================
    # 4. 학습 루프
    # ==========================================
    print("\n[Start Training with Full Side Information]")
    for epoch in range(EPOCHS):
        start_time = time.time()
        model.train()
        total_loss = 0
        
        for batch_idx, batch in enumerate(train_loader):
            # 모든 데이터를 GPU로 이동
            history = batch['history'].to(DEVICE)
            tags = batch['tags'].to(DEVICE)
            artists = batch['artists'].to(DEVICE)
            genres = batch['genres'].to(DEVICE)
            
            pos_item = batch['pos_item'].to(DEVICE)
            neg_items = batch['neg_items'].to(DEVICE)
            
            # Positive 학습
            # 모델에 모든 정보 전달
            pos_pred = model(history, tags, artists, genres, pos_item)
            pos_label = torch.ones_like(pos_pred)
            pos_loss = criterion(pos_pred, pos_label)
            
            # Negative 학습            
            # [Batch, Seq] -> [Batch * num_neg, Seq]
            hist_exp = history.repeat_interleave(NUM_NEGATIVES, dim=0)
            tags_exp = tags.repeat_interleave(NUM_NEGATIVES, dim=0)
            art_exp = artists.repeat_interleave(NUM_NEGATIVES, dim=0)
            gen_exp = genres.repeat_interleave(NUM_NEGATIVES, dim=0)
            
            #[Batch, 4] -> [Batch * 4]
            neg_items_flat = neg_items.view(-1)
            
            neg_pred = model(hist_exp, tags_exp, art_exp, gen_exp, neg_items_flat)
            neg_label = torch.zeros_like(neg_pred)
            neg_loss = criterion(neg_pred, neg_label)
            
            # 역전파
            loss = pos_loss.mean() + neg_loss.mean()
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            if (batch_idx + 1) % 100 == 0:
                 print(f"   Epoch {epoch+1} | Batch {batch_idx+1}/{len(train_loader)} | Loss: {loss.item():.4f}")

        # 에폭 종료
        avg_loss = total_loss / len(train_loader)
        elapsed = time.time() - start_time
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"Epoch {epoch+1}/{EPOCHS} Finished | Loss: {avg_loss:.4f} | LR: {current_lr} | Time: {elapsed:.1f}s")
        
        scheduler.step(avg_loss)
        torch.save(model.state_dict(), f"checkpoint_epoch_{epoch+1}.pth")

    print("\n All Training Finished")

if __name__ == '__main__':
    train()