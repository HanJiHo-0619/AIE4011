import torch
import torch.nn as nn

class NeuMF(nn.Module):
    def __init__(self, num_items, num_tags, num_artists, num_genres, embed_dim, pretrained_weights=None):
        super(NeuMF, self).__init__() 
        # GMF 경로용 임베딩 User-Item ID 상호작용만
        self.gmf_item_embedding = nn.Embedding(num_items, embed_dim, padding_idx=0)
        # MLP 경로용 임베딩 Item ID뿐만 아니라 모든 부가 정보
        self.mlp_item_embedding = nn.Embedding(num_items, embed_dim, padding_idx=0)
        
        # 사이드 정보 임베딩(MLP)
        side_dim = 32
        self.tag_embedding = nn.Embedding(num_tags, side_dim, padding_idx=0)
        self.artist_embedding = nn.Embedding(num_artists, side_dim, padding_idx=0)
        self.genre_embedding = nn.Embedding(num_genres, side_dim, padding_idx=0)
        
        # Song2Vec 초기화 
        if pretrained_weights is not None:
            weight_tensor = torch.from_numpy(pretrained_weights).float()
            
            self.gmf_item_embedding.weight.data.copy_(weight_tensor)
            self.gmf_item_embedding.weight.data[0] = 0
            
            self.mlp_item_embedding.weight.data.copy_(weight_tensor)
            self.mlp_item_embedding.weight.data[0] = 0

        self.embed_dropout = nn.Dropout(0.2)

        # MLP Layers (Deep Interaction)
        # 입력 차원: User(Song) + Item(Song) + User(Tag) + User(Artist) + User(Genre)
        # (embed_dim * 2) + (side_dim * 3)
        mlp_input_dim = (embed_dim * 2) + (side_dim * 3)
        
        self.mlp_layers = nn.Sequential(
            nn.Linear(mlp_input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )

        # Fusion Layer (GMF + MLP) GMF출력(embed_dim) + MLP출력(32)
        self.predict_layer = nn.Linear(embed_dim + 32, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, history, tags, artists, genres, target_item):
        """
        GMF는 순수 ID 매칭, MLP는 풍부한 특성 매칭을 담당합니다.
        """
        # GMF Path (Only Song IDs)
        gmf_history = self.gmf_item_embedding(history)  # [Batch, Seq, Dim]
        gmf_user = self.embed_dropout(gmf_history).mean(dim=1)
        gmf_item = self.gmf_item_embedding(target_item)  # [Batch, Dim]
        # 내적
        gmf_vector = gmf_user * gmf_item  # [Batch, Dim]

        # MLP Path (Song IDs + Side Info)
        # Song ID
        mlp_history = self.mlp_item_embedding(history)
        mlp_user_song = self.embed_dropout(mlp_history).mean(dim=1)
        mlp_item = self.mlp_item_embedding(target_item)
        
        # Side Info (Tag, Artist, Genre)
        user_tag = self.tag_embedding(tags).mean(dim=1)
        user_art = self.artist_embedding(artists).mean(dim=1)
        user_gen = self.genre_embedding(genres).mean(dim=1)
        
        # 결합 
        mlp_input = torch.cat([mlp_user_song, mlp_item, user_tag, user_art, user_gen], dim=-1)
        
        #  비선형 변환
        mlp_vector = self.mlp_layers(mlp_input)     # [Batch, 32]

        # Fusion
        vector = torch.cat([gmf_vector, mlp_vector], dim=-1)
        output = self.sigmoid(self.predict_layer(vector))
        
        return output.view(-1)