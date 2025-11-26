import argparse
import numpy as np
from tqdm import tqdm
from audio_core import MusicNNExtractor, listar_arquivos_validos

def main():
    parser = argparse.ArgumentParser(description='Gerar Embeddings MusiCNN')
    parser.add_argument('--dataset', required=True, help='Pasta raiz das músicas')
    parser.add_argument('--output', default='db_musicnn.npz', help='Arquivo de saída')
    args = parser.parse_args()

    # 1. Listar Arquivos
    arquivos = listar_arquivos_validos(args.dataset)
    print(f"🎵 Total de arquivos encontrados: {len(arquivos)}")

    # 2. Inicializar Modelo
    extractor = MusicNNExtractor()
    
    embeddings_list = []
    paths_list = []

    # 3. Processar
    print("🚀 Iniciando extração de features (Isso pode demorar mais que o YAMNet)...")
    for path in tqdm(arquivos):
        emb = extractor.extract(path)
        if emb is not None:
            embeddings_list.append(emb)
            paths_list.append(path)

    # 4. Salvar em disco
    print(f"💾 Salvando banco de dados em {args.output}...")
    np.savez_compressed(args.output, embeddings=embeddings_list, paths=paths_list)
    print("✅ Concluído!")

if __name__ == "__main__":
    main()