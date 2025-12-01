import torch
import numpy as np
import os
import pickle
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence
import pandas as pd
import ast

# 모델 구조 불러오기
from model import NeuMF 

# ==========================================
# 1. 설정
# ==========================================
DATA_DIR = 'data/'
EMBED_DIM = 64
BATCH_SIZE = 100   # 평가 시 배치 사이즈 (너무 크면 메모리 부족할 수 있음)
TOP_K = 10         # 상위 10개 추천 성능 확인
NUM_NEGATIVES = 99 # 정답 1개 + 오답 99개 = 총 100개 중 순위 매기기
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==========================================
# 2. 평가용 데이터셋 (User별 후보군 100개 + 사이드 정보)
# ==========================================
class EvalDataset(Dataset):
    def __init__(self, val_path, song_matrix_path, num_negatives=99):
        self.data = pd.read_json(val_path, orient='records')
        self.num_negatives = num_negatives
        
        # 전체 곡 수 파악 (오답 뽑기 위해 필요)
        matrix = np.load(song_matrix_path)
        self.num_songs = matrix.shape[0]
        
        # 데이터 파싱 (문자열 -> 리스트)
        # 평가 데이터에도 tags, artists, genres 정보가 있어야 함 (전처리 v3 기준)
        cols_to_parse = ['songs', 'answers', 'tags', 'artists', 'genres']
        for col in cols_to_parse:
            if col in self.data.columns and len(self.data) > 0 and isinstance(self.data[col].iloc[0], str):
                self.data[col] = self.data[col].apply(ast.literal_eval)
            
        print(f"📦 평가 데이터 준비 중... (1 Positive vs {num_negatives} Negatives)")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        # 1. User Feature (Context)
        history = row['songs']
        tags = row['tags'] if 'tags' in row and isinstance(row['tags'], list) else []
        artists = row['artists'] if 'artists' in row and isinstance(row['artists'], list) else []
        genres = row['genres'] if 'genres' in row and isinstance(row['genres'], list) else []
        
        # 빈 리스트 처리
        if len(tags) == 0: tags = [0]
        if len(artists) == 0: artists = [0]
        if len(genres) == 0: genres = [0]

        # 2. Candidate Items (1 Pos + 99 Negs)
        answers = row['answers'] if isinstance(row['answers'], list) else []
        
        # 정답 중 1개만 평가 (NCF 표준)
        if len(answers) > 0:
            test_item = answers[0] 
        else:
            test_item = np.random.randint(0, self.num_songs)

        # 오답 샘플링
        candidates = [test_item] 
        while len(candidates) < self.num_negatives + 1:
            neg = np.random.randint(0, self.num_songs)
            if neg not in history and neg not in answers and neg not in candidates:
                candidates.append(neg)
        
        return {
            'history': torch.tensor(history, dtype=torch.long),
            'tags': torch.tensor(tags, dtype=torch.long),
            'artists': torch.tensor(artists, dtype=torch.long),
            'genres': torch.tensor(genres, dtype=torch.long),
            'candidates': torch.tensor(candidates, dtype=torch.long) # [100]
        }

def collate_fn_eval(batch):
    # Padding
    history_padded = pad_sequence([i['history'] for i in batch], batch_first=True, padding_value=0)
    tags_padded = pad_sequence([i['tags'] for i in batch], batch_first=True, padding_value=0)
    artists_padded = pad_sequence([i['artists'] for i in batch], batch_first=True, padding_value=0)
    genres_padded = pad_sequence([i['genres'] for i in batch], batch_first=True, padding_value=0)
    
    # Candidates Stack
    candidates = torch.stack([i['candidates'] for i in batch])
    
    return history_padded, tags_padded, artists_padded, genres_padded, candidates

# ==========================================
# 3. 평가 메인 로직
# ==========================================
def evaluate():
    print(f"🚀 Evaluation Device: {DEVICE}")

    # (1) 메타 데이터 로드 (모델 초기화용)
    matrix_path = os.path.join(DATA_DIR, 'song_embed_matrix.npy')
    map_path = os.path.join(DATA_DIR, 'id_maps.pkl')
    
    if not os.path.exists(map_path):
        print("🚨 Error: id_maps.pkl 파일이 없습니다.")
        return

    with open(map_path, 'rb') as f:
        maps = pickle.load(f)
    
    song_matrix = np.load(matrix_path)
    num_songs = song_matrix.shape[0]
    num_tags = len(maps.get('tag', {})) + 1
    num_artists = len(maps.get('artist', {})) + 1
    num_genres = len(maps.get('genre', {})) + 1

    # (2) 모델 로드
    # ★ 저장된 체크포인트 파일명 확인 (예: checkpoint_epoch_20.pth)
    checkpoint_path = 'checkpoint_epoch_20.pth' 
    
    if not os.path.exists(checkpoint_path):
        print(f"🚨 Error: 모델 파일({checkpoint_path})이 없습니다.")
        return

    print("📂 NeuMF 모델 로딩 중...")
    # 학습 때와 동일한 인자로 초기화해야 함
    model = NeuMF(
        num_items=num_songs, 
        num_tags=num_tags, 
        num_artists=num_artists, 
        num_genres=num_genres, 
        embed_dim=EMBED_DIM, 
        pretrained_weights=None # 평가 때는 가중치 로드 안 해도 됨 (state_dict로 덮어씀)
    )
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    # (3) 데이터 로드
    eval_ds = EvalDataset(
        val_path=os.path.join(DATA_DIR, 'val_data.json'),
        song_matrix_path=matrix_path,
        num_negatives=NUM_NEGATIVES
    )
    eval_loader = DataLoader(eval_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn_eval)

    # (4) 평가 루프
    hits = 0
    ndcgs = 0
    count = 0
    
    print(f"\n🔍 평가 시작 (Top-{TOP_K} Metric)...")
    
    with torch.no_grad():
        for batch_idx, (history, tags, artists, genres, candidates) in enumerate(eval_loader):
            # GPU 이동
            history = history.to(DEVICE)
            tags = tags.to(DEVICE)
            artists = artists.to(DEVICE)
            genres = genres.to(DEVICE)
            candidates = candidates.to(DEVICE) # [Batch, 100]
            
            # --- Expand Features ---
            # 후보군 100개 각각에 대해 유저 정보를 매칭해줘야 함
            batch_size = history.shape[0]
            num_cands = candidates.shape[1] # 100
            
            # 유저 정보 100배 복사
            hist_exp = history.repeat_interleave(num_cands, dim=0)
            tags_exp = tags.repeat_interleave(num_cands, dim=0)
            art_exp = artists.repeat_interleave(num_cands, dim=0)
            gen_exp = genres.repeat_interleave(num_cands, dim=0)
            
            # 후보 아이템 평탄화
            candidates_flat = candidates.view(-1)
            
            # 모델 예측
            scores = model(hist_exp, tags_exp, art_exp, gen_exp, candidates_flat) 
            
            # 점수 복구 [Batch, 100]
            scores = scores.view(batch_size, num_cands)
            
            # --- 채점 ---
            # 0번 인덱스가 정답
            _, topk_indices = torch.topk(scores, k=TOP_K) 
            topk_indices = topk_indices.cpu().numpy()
            
            for i in range(batch_size):
                rank_list = topk_indices[i]
                if 0 in rank_list:
                    hits += 1
                    rank_idx = np.where(rank_list == 0)[0][0]
                    ndcgs += 1.0 / np.log2((rank_idx + 1) + 1)
            
            count += batch_size
            
            if (batch_idx + 1) % 10 == 0:
                print(f"   Batch {batch_idx+1}/{len(eval_loader)} | HR@{TOP_K}: {hits/count:.4f} | nDCG@{TOP_K}: {ndcgs/count:.4f}")

    # 최종 결과
    hr = hits / count
    ndcg = ndcgs / count
    
    print(f"\n🏆 Final Result (NeuMF Side-Info Evaluation)")
    print(f"   📌 Hit Ratio@{TOP_K} : {hr:.4f}")
    print(f"   📌 nDCG@{TOP_K}      : {ndcg:.4f}")

if __name__ == '__main__':
    evaluate()