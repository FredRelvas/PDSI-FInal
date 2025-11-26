import argparse
import os
import sys
import subprocess
import numpy as np
from scipy.spatial.distance import cosine
from audio_core import YAMNetExtractor, MusicNNExtractor

def carregar_banco(db_path):
    """Carrega os embeddings e caminhos salvos."""
    print(f"📂 Carregando banco de dados: {db_path}")
    data = np.load(db_path)
    return data['embeddings'], data['paths']

def reproduzir_arquivo(caminho):
    """Abre o arquivo de áudio com o player padrão do sistema de forma não bloqueante."""
    try:
        if os.name == 'nt':  # Windows
            # startfile é assíncrono por padrão
            os.startfile(caminho)
        elif sys.platform == 'darwin':  # macOS
            # Popen garante que o python não espere o player fechar
            subprocess.Popen(('open', caminho))
        else:  # Linux (Ubuntu, Debian, etc.)
            # Popen garante que o python não espere o player fechar
            subprocess.Popen(('xdg-open', caminho))
    except Exception as e:
        print(f"❌ Erro ao tentar abrir o player: {e}")

def main():
    parser = argparse.ArgumentParser(description='Buscar Músicas Similares')
    parser.add_argument('--input', required=True, help='Arquivo de áudio para busca')
    parser.add_argument('--db', required=True, help='Caminho do arquivo .npz (ex: db_yamnet.npz)')
    parser.add_argument('--top', type=int, default=3, help='Número de resultados')
    parser.add_argument('--model', choices=['yamnet', 'musicnn', 'auto'], default='auto', 
                        help='Forçar qual modelo usar para extrair features do input (padrão: auto)')
    args = parser.parse_args()

    # 1. Definição do Modelo
    model_choice = args.model

    if model_choice == 'auto':
        if 'yamnet' in args.db.lower():
            model_choice = 'yamnet'
            print("🧠 Modo Auto: Detectado banco de dados YAMNet pelo nome do arquivo.")
        elif 'musicnn' in args.db.lower():
            model_choice = 'musicnn'
            print("🧠 Modo Auto: Detectado banco de dados MusiCNN pelo nome do arquivo.")
        else:
            print("⚠️ Aviso: Não foi possível detectar o modelo pelo nome do arquivo. Assumindo MusiCNN.")
            model_choice = 'musicnn'

    if model_choice == 'yamnet':
        extractor = YAMNetExtractor()
    else:
        extractor = MusicNNExtractor()

    # 2. Carregar Banco
    if not os.path.exists(args.db):
        print("❌ Erro: Banco de dados não encontrado. Rode o script gerar_*.py primeiro.")
        return
        
    db_embeddings, db_paths = carregar_banco(args.db)

    # 3. Processar o Input
    print(f"🎧 Processando input: {args.input}")
    target_emb = extractor.extract(args.input)
    
    if target_emb is None:
        print("❌ Não foi possível extrair features do input.")
        return

    # 4. Calcular Distâncias
    print("🔍 Calculando similaridade...")
    distances = []
    
    for idx, db_emb in enumerate(db_embeddings):
        if np.any(db_emb): 
            dist = cosine(target_emb, db_emb)
            distances.append((dist, db_paths[idx]))

    # 5. Ordenar e Exibir
    distances.sort(key=lambda x: x[0])
    
    top_results = []
    
    print(f"\n🏆 TOP {args.top} Músicas Mais Parecidas (Modelo: {model_choice.upper()}):")
    print("="*60)
    for i in range(min(args.top, len(distances))):
        score, path = distances[i]
        similarity = (1 - score) * 100
        filename = os.path.basename(path)
        folder = os.path.basename(os.path.dirname(path))
        
        top_results.append(path)
        
        print(f"{i+1}. {filename}")
        print(f"   📂 Artista/Pasta: {folder}")
        print(f"   📊 Similaridade: {similarity:.2f}%")
        print("-" * 60)

    # 6. Loop Interativo de Reprodução
    while True:
        try:
            print("\n🎵 Opções de Reprodução:")
            escolha = input(f"   Digite o número (1-{len(top_results)}) para ouvir ou 's' para Sair: ").strip().lower()
            
            if escolha in ['s', 'sair', 'q', 'quit', 'exit']:
                print("👋 Encerrando.")
                break
            
            idx = int(escolha) - 1
            if 0 <= idx < len(top_results):
                musica_escolhida = top_results[idx]
                print(f"▶️ Reproduzindo: {os.path.basename(musica_escolhida)}...")
                reproduzir_arquivo(musica_escolhida)
                # O loop continua aqui imediatamente, voltando para o 'input' acima
            else:
                print("⚠️ Número inválido, tente novamente.")
                
        except ValueError:
            print("⚠️ Entrada inválida. Digite um número ou 's'.")
        except KeyboardInterrupt:
            print("\n👋 Encerrando.")
            break

if __name__ == "__main__":
    main()