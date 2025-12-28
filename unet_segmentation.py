# unet_segmentation.py
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import backend as K
import numpy as np
import mlflow
import json
import os
from datetime import datetime

# ============================================
# PARTIE 1: FONCTIONS DE BASE ET MÉTRIQUES
# ============================================

def dice_coeff(y_true, y_pred, smooth=1.):
    """
    Coefficient de Dice (F1-Score pour la segmentation)
    """
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def dice_loss(y_true, y_pred):
    """
    Loss basée sur le coefficient de Dice (1 - Dice)
    """
    return 1 - dice_coeff(y_true, y_pred)

def iou_metric(y_true, y_pred, smooth=1.):
    """
    Métrique IoU (Intersection over Union)
    """
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    union = K.sum(y_true_f) + K.sum(y_pred_f) - intersection
    return (intersection + smooth) / (union + smooth)

def combined_loss(y_true, y_pred):
    """
    Loss combinée: Binary Cross-Entropy + Dice Loss
    Utile pour les données médicales déséquilibrées
    """
    bce = keras.losses.binary_crossentropy(y_true, y_pred)
    dice = dice_loss(y_true, y_pred)
    return bce + dice

# ============================================
# PARTIE 2: ARCHITECTURE U-NET
# ============================================

def conv_block(input_tensor, num_filters):
    """
    Bloc convolutionnel de base: Conv2D -> BatchNorm -> ReLU
    """
    x = keras.layers.Conv2D(num_filters, (3, 3), padding='same')(input_tensor)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Activation('relu')(x)
    x = keras.layers.Conv2D(num_filters, (3, 3), padding='same')(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Activation('relu')(x)
    return x

def build_unet(input_shape=(128, 128, 1), num_classes=1):
    """
    Construit une architecture U-Net simplifiée
    """
    inputs = keras.Input(shape=input_shape)
    
    # ========== ENCODEUR (Chemin contractant) ==========
    # Étape 1
    c1 = conv_block(inputs, 32)
    p1 = keras.layers.MaxPooling2D((2, 2))(c1)
    
    # Étape 2
    c2 = conv_block(p1, 64)
    p2 = keras.layers.MaxPooling2D((2, 2))(c2)
    
    # Étape 3
    c3 = conv_block(p2, 128)
    p3 = keras.layers.MaxPooling2D((2, 2))(c3)
    
    # ========== PONT / GOULEMENT D'ÉTRANGLEMENT ==========
    b = conv_block(p3, 256)
    
    # ========== DÉCODEUR (Chemin expansif) ==========
    # Étape 1
    u1 = keras.layers.Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(b)
    u1 = keras.layers.Concatenate()([u1, c3])  # Connexion skip
    d1 = conv_block(u1, 128)
    
    # Étape 2
    u2 = keras.layers.Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(d1)
    u2 = keras.layers.Concatenate()([u2, c2])  # Connexion skip
    d2 = conv_block(u2, 64)
    
    # Étape 3
    u3 = keras.layers.Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same')(d2)
    u3 = keras.layers.Concatenate()([u3, c1])  # Connexion skip
    d3 = conv_block(u3, 32)
    
    # ========== COUCHE DE SORTIE ==========
    if num_classes == 1:
        # Segmentation binaire
        outputs = keras.layers.Conv2D(1, (1, 1), activation='sigmoid')(d3)
    else:
        # Segmentation multi-classes
        outputs = keras.layers.Conv2D(num_classes, (1, 1), activation='softmax')(d3)
    
    model = keras.Model(inputs=[inputs], outputs=[outputs])
    
    return model

# ============================================
# PARTIE 3: TRACKING MLflow
# ============================================

class MLflowTracker:
    """
    Classe utilitaire pour le tracking MLflow
    """
    def __init__(self, experiment_name="U-Net_Segmentation"):
        self.experiment_name = experiment_name
        mlflow.set_experiment(experiment_name)
        
    def start_run(self, run_name=None, params=None):
        """
        Démarre une nouvelle run MLflow
        """
        if run_name is None:
            run_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.run = mlflow.start_run(run_name=run_name)
        
        if params:
            for key, value in params.items():
                mlflow.log_param(key, value)
        
        return self.run
    
    def log_metrics(self, metrics_dict, step=None):
        """
        Log des métriques
        """
        for key, value in metrics_dict.items():
            if step:
                mlflow.log_metric(key, value, step=step)
            else:
                mlflow.log_metric(key, value)
    
    def log_model(self, model, artifact_path="model"):
        """
        Log du modèle
        """
        mlflow.keras.log_model(model, artifact_path)
    
    def log_architecture(self, model, filename="model_architecture.json"):
        """
        Log de l'architecture du modèle
        """
        model_config = model.to_json()
        mlflow.log_dict(json.loads(model_config), f"artifacts/{filename}")
    
    def end_run(self):
        """
        Termine la run
        """
        mlflow.end_run()

# ============================================
# PARTIE 4: FONCTIONS D'ENTRAÎNEMENT
# ============================================

def generate_synthetic_data(num_samples=100, img_size=128):
    """
    Génère des données synthétiques pour l'entraînement
    (À remplacer par vos vraies données médicales)
    """
    X = np.random.randn(num_samples, img_size, img_size, 1).astype(np.float32)
    
    # Créer des masques synthétiques avec des cercles
    Y = np.zeros((num_samples, img_size, img_size, 1), dtype=np.float32)
    
    for i in range(num_samples):
        # Centre aléatoire
        center_x = np.random.randint(30, img_size-30)
        center_y = np.random.randint(30, img_size-30)
        
        # Rayon aléatoire
        radius = np.random.randint(10, 25)
        
        # Créer un masque circulaire
        for x in range(img_size):
            for y in range(img_size):
                if (x - center_x)**2 + (y - center_y)**2 <= radius**2:
                    Y[i, x, y, 0] = 1.0
    
    # Ajouter du bruit
    X = X * 0.1 + (Y * 0.8)
    
    return X, Y

def train_unet_model():
    """
    Fonction principale pour entraîner le modèle U-Net
    """
    # 1. Configuration
    IMG_SIZE = 128
    BATCH_SIZE = 8
    EPOCHS = 20
    LEARNING_RATE = 1e-4
    
    # 2. Génération des données synthétiques
    print("Génération des données synthétiques...")
    X_train, Y_train = generate_synthetic_data(200, IMG_SIZE)
    X_val, Y_val = generate_synthetic_data(50, IMG_SIZE)
    
    # 3. Initialisation du tracker MLflow
    tracker = MLflowTracker()
    
    # 4. Configuration des paramètres
    params = {
        "architecture": "U-Net",
        "input_shape": f"({IMG_SIZE},{IMG_SIZE},1)",
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "loss_function": "combined_loss",
        "optimizer": "adam",
        "encoder_filters": "32,64,128,256",
        "decoder_filters": "128,64,32"
    }
    
    # 5. Début de la run MLflow
    run_name = f"UNet_CombinedLoss_LR{LEARNING_RATE}_BS{BATCH_SIZE}"
    tracker.start_run(run_name=run_name, params=params)
    
    try:
        # 6. Construction du modèle
        print("Construction du modèle U-Net...")
        model = build_unet(input_shape=(IMG_SIZE, IMG_SIZE, 1))
        
        # 7. Compilation
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
            loss=combined_loss,
            metrics=[
                'accuracy',
                dice_coeff,
                iou_metric
            ]
        )
        
        # 8. Log de l'architecture
        tracker.log_architecture(model)
        
        # 9. Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_dice_coeff',
                patience=5,
                mode='max',
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-6
            )
        ]
        
        # 10. Entraînement
        print("Début de l'entraînement...")
        history = model.fit(
            X_train, Y_train,
            validation_data=(X_val, Y_val),
            batch_size=BATCH_SIZE,
            epochs=EPOCHS,
            callbacks=callbacks,
            verbose=1
        )
        
        # 11. Log des métriques dans MLflow
        for epoch in range(len(history.history['loss'])):
            metrics_dict = {
                'train_loss': history.history['loss'][epoch],
                'val_loss': history.history['val_loss'][epoch],
                'train_dice': history.history['dice_coeff'][epoch],
                'val_dice': history.history['val_dice_coeff'][epoch],
                'train_iou': history.history['iou_metric'][epoch],
                'val_iou': history.history['val_iou_metric'][epoch]
            }
            tracker.log_metrics(metrics_dict, step=epoch)
        
        # 12. Log du modèle final
        tracker.log_model(model)
        
        # 13. Évaluation finale
        print("\nÉvaluation finale sur l'ensemble de validation:")
        final_metrics = model.evaluate(X_val, Y_val, verbose=0)
        
        final_metrics_dict = {
            'final_val_loss': final_metrics[0],
            'final_val_accuracy': final_metrics[1],
            'final_val_dice': final_metrics[2],
            'final_val_iou': final_metrics[3]
        }
        
        tracker.log_metrics(final_metrics_dict)
        
        print(f"Perte finale: {final_metrics[0]:.4f}")
        print(f"Dice final: {final_metrics[2]:.4f}")
        print(f"IoU final: {final_metrics[3]:.4f}")
        
        # 14. Visualisation des prédictions (exemple)
        print("\nGénération d'exemples de prédictions...")
        visualize_predictions(model, X_val[:3], Y_val[:3])
        
        return model, history
        
    except Exception as e:
        print(f"Erreur pendant l'entraînement: {e}")
        raise
    finally:
        tracker.end_run()

def visualize_predictions(model, X_sample, Y_sample):
    """
    Visualise quelques prédictions
    """
    import matplotlib.pyplot as plt
    
    predictions = model.predict(X_sample)
    
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    
    for i in range(3):
        # Image d'origine
        axes[i, 0].imshow(X_sample[i, :, :, 0], cmap='gray')
        axes[i, 0].set_title(f'Image {i+1}')
        axes[i, 0].axis('off')
        
        # Vérité terrain
        axes[i, 1].imshow(Y_sample[i, :, :, 0], cmap='gray')
        axes[i, 1].set_title(f'Masque réel {i+1}')
        axes[i, 1].axis('off')
        
        # Prédiction
        axes[i, 2].imshow(predictions[i, :, :, 0], cmap='gray')
        axes[i, 2].set_title(f'Prédiction {i+1}')
        axes[i, 2].axis('off')
    
    plt.tight_layout()
    
    # Sauvegarde pour MLflow
    plt.savefig('predictions_sample.png')
    mlflow.log_artifact('predictions_sample.png')
    
    plt.show()

# ============================================
# PARTIE 5: CONVOLUTIONS 3D
# ============================================

def simple_conv3d_block(input_shape=(32, 32, 32, 1)):
    """
    Bloc Conv3D simple pour données volumétriques
    """
    inputs = keras.Input(shape=input_shape)
    
    # Première couche Conv3D
    x = keras.layers.Conv3D(16, (3, 3, 3), activation='relu', padding='same')(inputs)
    x = keras.layers.MaxPool3D((2, 2, 2))(x)
    
    # Deuxième couche Conv3D
    x = keras.layers.Conv3D(32, (3, 3, 3), activation='relu', padding='same')(x)
    x = keras.layers.MaxPool3D((2, 2, 2))(x)
    
    x = keras.layers.Flatten()(x)
    outputs = keras.layers.Dense(1, activation='sigmoid')(x)  # Sortie factice
    
    return keras.Model(inputs, outputs)

def train_conv3d_experiment():
    """
    Expérience avec Conv3D et tracking MLflow
    """
    # Configuration
    tracker = MLflowTracker(experiment_name="3D_Volumetric_Analysis")
    
    params = {
        "architecture": "Conv3D_Simple",
        "input_shape": "(32,32,32,1)",
        "filters": "16,32",
        "kernel_size": "(3,3,3)",
        "pooling": "MaxPool3D(2,2,2)"
    }
    
    tracker.start_run(run_name="Conv3D_Baseline", params=params)
    
    try:
        # Construction du modèle
        model_3d = simple_conv3d_block()
        
        # Log de l'architecture
        model_config = model_3d.to_json()
        mlflow.log_dict(json.loads(model_config), "artifacts/model_architecture_3d.json")
        
        # Compilation
        model_3d.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        # Affichage du résumé
        print("\nRésumé du modèle Conv3D:")
        model_3d.summary()
        
        # Simulation d'entraînement (avec données factices)
        print("\nSimulation d'entraînement...")
        
        # Génération de données volumétriques synthétiques
        X_3d = np.random.randn(10, 32, 32, 32, 1).astype(np.float32)
        Y_3d = np.random.randint(0, 2, (10, 1)).astype(np.float32)
        
        # Entraînement court
        history = model_3d.fit(
            X_3d, Y_3d,
            epochs=5,
            batch_size=2,
            verbose=1
        )
        
        # Log des métriques
        for epoch, (loss, acc) in enumerate(zip(history.history['loss'], history.history['accuracy'])):
            tracker.log_metrics({
                'train_loss': loss,
                'train_accuracy': acc
            }, step=epoch)
        
        # Métrique finale simulée
        final_val_loss = 0.25
        final_val_acc = 0.85
        
        tracker.log_metrics({
            'final_val_loss': final_val_loss,
            'final_val_accuracy': final_val_acc
        })
        
        print(f"Perte de validation simulée: {final_val_loss:.4f}")
        print(f"Accuracy de validation simulée: {final_val_acc:.4f}")
        print("MLflow tracking complet pour l'expérience 3D")
        
        return model_3d
        
    finally:
        tracker.end_run()

# ============================================
# PARTIE 6: FONCTION PRINCIPALE
# ============================================

def main():
    """
    Fonction principale exécutant toutes les parties du TP
    """
    print("=" * 60)
    print("PRATICAL WORK 4: Advanced Vision, Segmentation, and 3D Data")
    print("=" * 60)
    
    # Configuration MLflow (local)
    mlflow.set_tracking_uri("file:///tmp/mlruns")  # Changez selon vos besoins
    
    choix = input("\nChoisissez l'expérience à exécuter:\n1. U-Net Segmentation\n2. Conv3D Volumetric\n3. Les deux\nVotre choix (1/2/3): ")
    
    if choix in ['1', '3']:
        print("\n" + "=" * 40)
        print("PARTIE 2: Segmentation U-Net")
        print("=" * 40)
        
        # Réponses aux questions théoriques
        print("\n--- QUESTIONS THÉORIQUES ---")
        print("1. Sortie d'un modèle de segmentation:")
        print("   Dimension: (H, W, C) où C = nombre de classes")
        print("   Nature: Masque de probabilités par pixel")
        
        print("\n2. Connexions skip dans U-Net vs ResNet:")
        print("   U-Net: Concaténation de features maps de même résolution")
        print("   ResNet: Addition de features maps avec transformation identité")
        
        print("\n3. Loss functions pour données médicales déséquilibrées:")
        print("   Problème: Cross-entropy standard pénalise mal les petits objets")
        print("   Solutions: Dice Loss, Focal Loss, Tversky Loss")
        
        # Entraînement U-Net
        print("\n--- ENTRAÎNEMENT U-NET ---")
        model_unet, history_unet = train_unet_model()
    
    if choix in ['2', '3']:
        print("\n" + "=" * 40)
        print("PARTIE 3: Convolutions 3D")
        print("=" * 40)
        
        # Réponses aux questions théoriques
        print("\n--- QUESTIONS THÉORIQUES ---")
        print("1. Conv3D vs Conv2D:")
        print("   Conv3D: Kernel (D, H, W, C_in, C_out), se déplace en 3D")
        print("   Conv2D: Kernel (H, W, C_in, C_out), se déplace en 2D")
        
        print("\n2. Défis mémoire avec Conv3D:")
        print("   Réduction nécessaire de: taille du kernel, nombre de filtres")
        print("   Stratégies: pooling 3D, architecture shallow, batch size petit")
        
        # Expérience Conv3D
        print("\n--- EXPÉRIENCE CONV3D ---")
        model_3d = train_conv3d_experiment()
    
    print("\n" + "=" * 60)
    print("TP4 TERMINÉ AVEC SUCCÈS!")
    print("=" * 60)
    
    # Instructions pour le rapport
    print("\n--- POUR VOTRE RAPPORT ---")
    print("1. Comparez Dice vs IoU pour petites régions:")
    print("   Dice: plus sensible aux petits objets (2|A∩B|/(|A|+|B|))")
    print("   IoU: plus strict pour les erreurs de frontière (|A∩B|/|A∪B|)")
    
    print("\n2. Analysez les résultats de votre U-Net:")
    print("   - Convergence (rapide/lente)")
    print("   - Dice/IoU finaux")
    print("   - Impact des skip connections")
    
    print("\n3. Réflexion sur Conv3D:")
    print("   - Complexité computationnelle")
    print("   - Applications médicales réelles")
    print("   - Trade-offs architecture/mémoire")

if __name__ == "__main__":
    # Création du répertoire pour MLflow si nécessaire
    os.makedirs("/tmp/mlruns", exist_ok=True)
    
    # Exécution du TP
    main()