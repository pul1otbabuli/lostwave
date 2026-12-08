// LostwaveSong.cs - plays lostwave stems sample-synced in Unity (AudioSource.PlayScheduled).
// NOT TESTED IN UNITY by the lostwave authors: written from the Unity scripting docs. Please report issues.
//
// Usage: add to a GameObject, drag song.json into `songJson` and the stem WAVs into `stemClips`
// (names must match the "name" fields in song.json, e.g. "pad", "drums"; the folder layout comes from
// `lostwave pack --engine unity`). Import settings for loops: Load Type = Decompress On Load or Streaming,
// Compression = PCM or ADPCM (Vorbis can add a tiny gap at the loop point), Preserve Sample Rate.
using System.Collections.Generic;
using UnityEngine;

public class LostwaveSong : MonoBehaviour
{
    [System.Serializable] public class StemInfo { public string name; public string file; }
    [System.Serializable] public class SongInfo
    {
        public string style; public float bpm; public int bars; public int beats_per_bar;
        public bool loop; public int loop_samples; public int sample_rate; public StemInfo[] stems;
    }

    public TextAsset songJson;
    public AudioClip[] stemClips;
    public bool playOnStart = true;
    [Range(0f, 1f)] public float volume = 1f;

    public SongInfo Info { get; private set; }
    readonly Dictionary<string, AudioSource> sources = new Dictionary<string, AudioSource>();
    double startDsp;

    void Awake()
    {
        Info = JsonUtility.FromJson<SongInfo>(songJson.text);
        foreach (var clip in stemClips)
        {
            var src = gameObject.AddComponent<AudioSource>();
            src.clip = clip;
            src.loop = Info.loop;
            src.playOnAwake = false;
            src.volume = volume;
            sources[Norm(clip.name)] = src;   // clip "pad" or "DarkAmbient_Pad" -> "pad" / "darkambientpad"
        }
    }

    void Start() { if (playOnStart) Play(); }

    /// Start every stem on the same DSP sample, 0.1 s from now.
    public void Play()
    {
        startDsp = AudioSettings.dspTime + 0.1;
        foreach (var src in sources.Values) src.PlayScheduled(startDsp);
    }

    public void Stop() { foreach (var src in sources.Values) src.Stop(); }

    /// Turn a stem on/off: SetStem("drums", false).
    public void SetStem(string stemName, bool on)
    {
        string key = Norm(stemName);
        foreach (var kv in sources)
            if (kv.Key.EndsWith(key)) kv.Value.volume = on ? volume : 0f;
    }

    static string Norm(string s) => s.Replace("_", "").ToLowerInvariant();

    public double BarSeconds => Info.beats_per_bar * 60.0 / Info.bpm;

    /// DSP time of the next bar line: use it with PlayScheduled for one-shots on the music grid.
    public double NextBarDsp()
    {
        double elapsed = AudioSettings.dspTime - startDsp;
        double bars = System.Math.Ceiling(elapsed / BarSeconds);
        return startDsp + bars * BarSeconds;
    }
}
