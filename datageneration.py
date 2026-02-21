import numpy as np
from tensorflow.keras import layers, models 
import mido
from mido import MidiFile, MidiTrack, Message

# ── 2. Préparation du dataset ────────────────────────────────
def generate_musical_dataset(num_samples, sequence_length, num_notes):
    dataset = []
    for _ in range(num_samples):
        # Générer un motif simple (par exemple, une gamme ascendante)
        sequence = np.zeros((sequence_length, num_notes))
        for t in range(sequence_length):
            note = t % num_notes  # Note active à ce pas de temps
            sequence[t, note] = 1.0  # Activer la note
        dataset.append(sequence)
    return np.array(dataset)


# Paramètres globaux
num_samples = 1000   # nombre de séquences
sequence_length = 32  # pas de temps par séquence
num_notes = 88        # touches du piano standard

dataset = generate_musical_dataset(num_samples, sequence_length, num_notes)

# Afficher la forme du dataset
print(dataset.shape)  # (1000, 64, 88)

# Afficher un exemple de séquence
print(dataset[0])  # Une matrice de taille (64, 88)
# ── 3.Construction de l'autoencodeur ──────────────────────────────── 
input_shape  = (sequence_length, num_notes)
encoding_dim = 32          # dimension de l'espace latent (paramètre personnel)

# Encodeur
input_seq = layers.Input(shape=input_shape)
x         = layers.Flatten()(input_seq)
encoded   = layers.Dense(encoding_dim, activation='relu')(x)

# Décodeur
x       = layers.Dense(int(np.prod(input_shape)), activation='sigmoid')(encoded)
decoded = layers.Reshape(input_shape)(x)

# Modèle complet
autoencoder = models.Model(input_seq, decoded)

# Compilation  (optimizer : adam — paramètre personnel)
autoencoder.compile(optimizer='adam', loss='binary_crossentropy')

autoencoder.summary()
# ── 4. Entraînement ──────────────────────────────────────────
print("\n--- Entraînement de l'autoencodeur ---")
autoencoder.fit(
    dataset, dataset,
    epochs           = 50,
    batch_size       = 256,
    shuffle          = True,
    validation_split = 0.1
)
# ── 5. Génération de musique ─────────────────────────────────
def generate_music(autoencoder, num_sequences, sequence_length, num_notes):
    random_sequences   = np.random.randint(2, size=(num_sequences, sequence_length, num_notes))
    generated_sequences = autoencoder.predict(random_sequences)
    return generated_sequences

print("\n--- Génération de musique ---")
generated_music = generate_music(autoencoder, 1, sequence_length, num_notes)

# Binarisation avec le seuil  (0.5)
seuil       = 0.5
test_matrix = (generated_music[0] > seuil).astype(int)
print("Forme de la séquence générée :", test_matrix.shape)   # (32, 88)
# ── 6. Conversion en fichier MIDI ────────────────────────────
def matrix_to_midi(matrix, output_file="generated_music.mid", tempo=500000, instrument=0):
    """
    Convertit une matrice binaire (sequence_length × num_notes) en fichier MIDI.

    Paramètres :
        matrix      : np.array de taille (sequence_length, num_notes)
        output_file : nom du fichier MIDI de sortie
        tempo       : µs par noire (500 000 = 120 BPM)
        instrument  : numéro de programme MIDI (0 = Acoustic Grand Piano)
    """
    mid   = MidiFile()
    track = MidiTrack()
    mid.tracks.append(track)

    # Tempo
    track.append(mido.MetaMessage('set_tempo', tempo=tempo))

    # Instrument (canal 0)
    track.append(Message('program_change', program=instrument, time=0))

    ticks_per_step = 480   # durée d'un pas de temps en ticks

    for time_step in range(matrix.shape[0]):
        for note in range(matrix.shape[1]):
            if matrix[time_step, note] > 0.5:   # note active
                track.append(Message('note_on',  note=note + 21, velocity=90, time=0))
                track.append(Message('note_off', note=note + 21, velocity=90, time=ticks_per_step))

    mid.save(output_file)
    print(f"Fichier MIDI sauvegardé : {output_file}")

matrix_to_midi(test_matrix, "generated_music.mid")
print("Terminé ! Ouvrez 'generated_music.mid' avec VLC pour écouter.")