import re
import numpy as np
import torch
import torch.nn.functional
from typing import Dict, List, Optional, Tuple, NamedTuple, Any, Sequence
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import soundfile as sf

SF = 24_000
LABEL_HOP_SAMPLES = 2_400
NUM_ACS = 8
STFT_WIN_SAMPLES = 960
STFT_HOP_SAMPLES = 480
CAUSAL_LOOKBACK = STFT_WIN_SAMPLES - STFT_HOP_SAMPLES
NUM_CHANNELS = 4

ACS_CHANNEL_PERMS = (
    [0, 1, 2, 3],  # k=0: identity      -> ( x,  y,  z)
    [1, 3, 0, 2],  # k=1: az + 90, -el  -> (-y,  x, -z)
    [2, 0, 3, 1],  # k=2: az - 90, -el  -> ( y, -x, -z)
    [3, 2, 1, 0],  # k=3: az + 180, el  -> (-x, -y,  z)
    [1, 0, 3, 2],  # k=4: -az, -el      -> ( x, -y, -z)
    [2, 3, 0, 1],  # k=5: 180 - az, -el -> (-x,  y, -z)
    [0, 2, 1, 3],  # k=6: 90 - az, el   -> ( y,  x,  z)
    [3, 1, 2, 0],  # k=7: -90 - az, el  -> (-y, -x,  z)
)

ACS_DOA_MATRICES = torch.tensor(
    [
        [[ 1,  0,  0], [ 0,  1,  0], [ 0,  0,  1]],  # k=0
        [[ 0, -1,  0], [ 1,  0,  0], [ 0,  0, -1]],  # k=1
        [[ 0,  1,  0], [-1,  0,  0], [ 0,  0, -1]],  # k=2
        [[-1,  0,  0], [ 0, -1,  0], [ 0,  0,  1]],  # k=3
        [[ 1,  0,  0], [ 0, -1,  0], [ 0,  0, -1]],  # k=4
        [[-1,  0,  0], [ 0,  1,  0], [ 0,  0, -1]],  # k=5
        [[ 0,  1,  0], [ 1,  0,  0], [ 0,  0,  1]],  # k=6
        [[ 0, -1,  0], [-1,  0,  0], [ 0,  0,  1]],  # k=7
    ],
    dtype=torch.float32,
)



def sph_deg_to_unit_vec(az_deg: float, el_deg: float) -> Tuple[float, float, float]:
    """Convert (azimuth, elevation) in degrees to a 3D Cartesian unit vector."""
    az = np.deg2rad(az_deg)
    el = np.deg2rad(el_deg)
    return float(np.cos(el) * np.cos(az)), float(np.cos(el) * np.sin(az)), float(np.sin(el)) #cos theta cos phi, cos theta sin phi, sin theta, r is one.

#check this one at the end.
def parse_room_id(stem: str) -> str:
    """Extract room identifier (e.g. 'room21') from STARSS23 filename for stratified splits."""
    m = re.search(r"(room\d+)", stem)
    return m.group(1) if m else "unknown"

def coordinator(metadata_dirs: Sequence[Path], data_dirs: Sequence[Path]) -> List[Dict]:
    
    metadata: Dict[str,Path] = {} #create a dic of annotations to directly access the csv file when needed.
    for folder in metadata_dirs : #both rooms add the sorted list components to dict.
        for csv in sorted(Path(folder).glob("*.csv")):
            metadata[csv.stem] = csv

    records : List[Dict] = []
    for folder in data_dirs:
        site = "sony" if "sony" in Path(folder).name.lower() else "tau"
        for wav in sorted(Path(folder).glob("*.wav")):
            info = sf.info(wav)
            try:
                test = metadata[wav.stem]
            except KeyError:
                raise FileNotFoundError(f"Annotation not found for {wav.name}")
            
            if info.channels != NUM_CHANNELS or info.samplerate != SF:
                raise ValueError("Audio specs mismatch.")

            label_frames = info.frames//LABEL_HOP_SAMPLES

            records.append(
                {
                    "name" : wav.stem,
                    "path" : wav,
                    "room_id" : parse_room_id(wav.stem),
                    "site" : site,
                    "annotation" : metadata[wav.stem],
                    "n_samples" : info.frames,
                    "n_frames" : label_frames

                }
            )
    return records

class Truth(NamedTuple):

    meta: torch.Tensor
    doa: torch.Tensor

    @property
    def class_id(self) -> torch.Tensor:
        # Shape: (..., T, P); values in {0..12} for active events, -1 for inactive
        return self.meta[..., 0]

    @property
    def source_id(self) -> torch.Tensor:
        # Shape: (..., T, P); actor index for active events, -1 for inactive
        return self.meta[..., 1]

    @property
    def active(self) -> torch.Tensor:
        # Boolean mask of shape (..., T, P); True only for real sound events
        return self.meta[..., 0] >= 0

    def to(self, device): return Truth(self.meta.to(device), self.doa.to(device))


class STARSS23(Dataset):


    def __init__(
            self,
            records: List[Dict],
            chunk_frames: Optional[int] = 100, #100 frames of 100 ms = 10s
            stride: Optional[int] = 50,
            preparse_csv: bool = True,
            augment: bool = True,
            max_polyphony: int = 6 # this is the maximum number of devices which can be present at once (in the dataset)
            ):

        #placeholders initialized.

        self.records = records
        self.chunk_frames = chunk_frames
        self.stride = stride if stride is not None else self.chunk_frames
        self.augment = augment
        self.max_polyphony = max_polyphony
        
        self.annotations: Optional[List[Dict]] = None
        if preparse_csv:
                self.annotations = [self._parse_annotation(record["annotation"]) for record in self.records]

        self.index_table: List[Tuple[int, int, int]] = self._index_table(self.records, self.chunk_frames, self.stride)


    @staticmethod
    def _index_table(
        records: List[Dict],
        chunk_frames: Optional[int],
        stride: Optional[int]
        ) -> List[Tuple[int, int, int]]:

        #value-validation
        if chunk_frames is not None:
            if chunk_frames <= 0:
                raise ValueError(f"chunk_frames must be > 0, got {chunk_frames}")
                
            stride = chunk_frames if stride is None else stride
            if stride <= 0:
                raise ValueError(f"stride must be > 0, got {stride}")

        #begin
        table = []
        for clip_idx, record in enumerate(records):
            n_frames = record["n_frames"]
            if chunk_frames is None:
                table.append((clip_idx, 0, n_frames))
            else:

                current = 0
                if chunk_frames >= n_frames:
                    table.append((clip_idx, 0, chunk_frames)) #this case has to be handled in get item separatedly for zero padding.
                    continue
                while current < n_frames - chunk_frames:
                    table.append((clip_idx, current, chunk_frames))
                    current+=stride
                #edge handling
                table.append((clip_idx, n_frames - chunk_frames, chunk_frames ))

        return table


    @staticmethod
    def _parse_annotation(path: Path) -> Dict[int,List[Tuple[int, int, float, float, float]]]:
        
        
        events_by_frame: Dict[int,List[Tuple[int, int, float, float, float]]] = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",")
                frame_idx = int(parts[0])
                class_idx = int(parts[1])
                source_idx = int(parts[2])
                x, y, z = sph_deg_to_unit_vec(float(parts[3]), float(parts[4]))
                events_by_frame.setdefault(frame_idx, []).append((class_idx, source_idx, x, y, z))
        return events_by_frame

    @staticmethod
    def audio_augmentor(
        wav: torch.Tensor,
        truth: Truth,
        acs_k: int,
    ) -> Tuple[torch.Tensor,Truth]:
        
        if acs_k < 0 or acs_k>= NUM_ACS: raise ValueError("Can't do these many permutations.")

        if acs_k == 0: return wav, truth

        wav_perm = wav[ACS_CHANNEL_PERMS[acs_k]].contiguous()
        rotate = ACS_DOA_MATRICES[acs_k]
        doa_perm = truth.doa @ rotate.T

        return wav_perm, Truth(meta=truth.meta, doa=doa_perm)
        

    def _generate_tensor(self, data_point: Tuple[int, int, int]): #takes an element of the index table list.

        clip_idx, start, delta = data_point
        if start < 0 or delta <= 0: raise ValueError("Something went wrong with your records.")

        record = self.records[clip_idx]
        n_frames = record["n_frames"]
        polyphony = self.max_polyphony

        meta = torch.full((delta, polyphony, 2), -1, dtype = torch.long)
        doa = torch.full((delta, polyphony, 3), 0, dtype=torch.float32)

        valid_end = min(start + delta, n_frames)
        if start >= valid_end: return Truth(meta=meta, doa=doa)

        slot_count = [0]*delta

        if self.annotations is not None:
            events_by_frame = self.annotations[clip_idx]
            for local_t in range(valid_end - start):
                frame_events = events_by_frame.get(start + local_t)

                if not frame_events: continue
                for slot, (cls_id, src_id, x, y, z) in enumerate(frame_events):

                    if slot >= polyphony: raise ValueError("You will have to increase the polyphony.")

                    meta[local_t, slot, 0] = cls_id
                    meta[local_t, slot, 1] = src_id
                    doa[local_t, slot , 0] = x
                    doa[local_t, slot, 1] = y
                    doa[local_t, slot, 2] = z
            return Truth(meta=meta, doa=doa)
        else:

            with open(record["annotation"], "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line: continue
                    parts = line.split(",")
                    frame_idx = int(parts[0])

                    if frame_idx < start or frame_idx >= valid_end: continue

                    local_t = frame_idx - start
                    slot = slot_count[local_t]

                    if slot >= polyphony: raise ValueError('You will have to change the polyphony.')
                    cls_id = int(parts[1])
                    src_id = int(parts[2])
                    x, y, z = sph_deg_to_unit_vec(float(parts[3]), float(parts[4]))


                    meta[local_t, slot, 0] = cls_id
                    meta[local_t, slot, 1] = src_id
                    doa[local_t, slot, 0] = x
                    doa[local_t, slot, 1] = y
                    doa[local_t, slot, 2] = z
                    slot_count[local_t] = slot + 1
            return Truth(meta=meta, doa=doa)

    def _causal_wav_reader(self, data_point : Tuple[int, int, int]) -> torch.Tensor:
        
        clip_idx, start_frame, num_frames = data_point
        if start_frame < 0 or num_frames<=0: raise ValueError("You will have to check your data.")

        record = self.records[clip_idx]
        n_samples = record["n_samples"]

        wanted_start = start_frame* LABEL_HOP_SAMPLES - CAUSAL_LOOKBACK
        wanted_end = (start_frame+num_frames) * LABEL_HOP_SAMPLES
        expected_length = wanted_end - wanted_start
        read_start = max(0, wanted_start)
        read_end = min(n_samples, wanted_end)

        left_pad = read_start - wanted_start
        right_pad = wanted_end - read_end

        if read_end <= read_start: return torch.zeros((NUM_CHANNELS, expected_length), dtype=torch.float32)
        else:
            wav, garbage = sf.read(
                record["path"],
                start = read_start,
                frames= read_end - read_start,
                dtype="float32",
                always_2d=True
            )

            wav = torch.from_numpy(wav.T)
            if left_pad>0 or right_pad>0: wav = torch.nn.functional.pad(wav, (left_pad, right_pad))
            else: wav = wav.contiguous()

            return wav


    def _resolve_index(self, idx: int) -> Tuple[int, int]:

        length = len(self)

        if idx < 0: idx+=length
        if idx < 0 or idx >= length: raise IndexError("You are going out of range.")
        if not self.augment: return 0, idx
        else: return divmod(idx, len(self.index_table))

    
    def __len__(self) -> int:
        """8 times if permutations happen and 1 times if not"""

        return NUM_ACS*len(self.index_table) if self.augment else len(self.index_table)

    
    def __getitem__(self, idx: int) -> Dict[str, Any]:

        acs_k, base_idx = self._resolve_index(idx)
        data_point = self.index_table[base_idx]
        clip_idx, start_frame, num_frames = data_point
        record = self.records[clip_idx]

        wav = self._causal_wav_reader(data_point=data_point)
        truth = self._generate_tensor(data_point=data_point)

        wav, truth = self.audio_augmentor(wav, truth, acs_k=acs_k)

        valid_frames = min(num_frames, max(0, record["n_frames"] - start_frame))

        return {
        "wav": wav,
        "truth": truth,
        "name": record["name"],
        "room_id": record["room_id"],
        "site": record["site"],
        "start_frame": start_frame,
        "valid_frames": valid_frames,
        "permutation": acs_k,
    }
