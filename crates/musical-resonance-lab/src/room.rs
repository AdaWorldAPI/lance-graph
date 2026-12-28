//! Observation paths: digital playback tap vs microphone in a small room.
//! Provenance is carried on every output frame and never merged implicitly.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathKind {
    DigitalPlaybackTap,
    MicrophoneRoom,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PathProvenance {
    pub kind: PathKind,
    pub room_reflections: bool,
    pub mic_transducer_lowpass: bool,
    pub position_id: u8,
}

pub const ROOM_BUF: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoomState {
    pub buf: [f64; ROOM_BUF],
    pub pos: usize,
    pub mic_lp: f64,
}

impl Default for RoomState {
    fn default() -> Self {
        Self {
            buf: [0.0; ROOM_BUF],
            pos: 0,
            mic_lp: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RoomPath {
    pub delays: [usize; 3],
    pub gains: [f64; 3],
    pub state: RoomState,
}

impl RoomPath {
    pub fn new(sample_rate: f64) -> Self {
        Self {
            delays: [
                (0.0113 * sample_rate) as usize,
                (0.0197 * sample_rate) as usize,
                (0.0311 * sample_rate) as usize,
            ],
            gains: [0.32, 0.21, 0.14],
            state: RoomState::default(),
        }
    }

    pub fn snapshot(&self) -> RoomState {
        self.state
    }

    pub fn restore(&mut self, s: RoomState) {
        self.state = s;
    }

    pub fn reset(&mut self) {
        self.state = RoomState::default();
    }

    pub fn observe(&mut self, body_out: f64, kind: PathKind) -> (f64, PathProvenance) {
        match kind {
            PathKind::DigitalPlaybackTap => (
                body_out,
                PathProvenance {
                    kind,
                    room_reflections: false,
                    mic_transducer_lowpass: false,
                    position_id: 0,
                },
            ),
            PathKind::MicrophoneRoom => {
                let mut y = body_out;
                for i in 0..3 {
                    let idx = (self.state.pos + ROOM_BUF - self.delays[i]) % ROOM_BUF;
                    y += self.gains[i] * self.state.buf[idx];
                }
                self.state.buf[self.state.pos] = body_out;
                self.state.pos = (self.state.pos + 1) % ROOM_BUF;
                // Microphone + preamp first-order lowpass (~9 kHz) and gain.
                self.state.mic_lp += 0.54 * (y - self.state.mic_lp);
                (
                    self.state.mic_lp * 1.4,
                    PathProvenance {
                        kind,
                        room_reflections: true,
                        mic_transducer_lowpass: true,
                        position_id: 1,
                    },
                )
            }
        }
    }
}
