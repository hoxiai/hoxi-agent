package agent

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"image/jpeg"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/hoxiai/hoxi-agent/subproc"
)

const (
	maxReadSeconds = 30
	maxReadFrames  = 32
	maxFramePixels = 1920 * 1080
)

type videoMetadata struct {
	Duration float64 `json:"duration_seconds"`
	Width    int     `json:"width"`
	Height   int     `json:"height"`
	FPS      float64 `json:"source_fps"`
	Audio    bool    `json:"has_audio"`
}

type videoSize struct {
	Width  int `json:"width"`
	Height int `json:"height"`
}

type videoReadOptions struct {
	Start      float64  `json:"start_seconds"`
	End        *float64 `json:"end_seconds"`
	Modalities []string `json:"modalities"`
	Frames     *struct {
		FPS  float64    `json:"fps"`
		Size *videoSize `json:"size"`
		Crop *struct {
			videoSize
			X int `json:"x"`
			Y int `json:"y"`
		} `json:"crop"`
	} `json:"frames"`
}

// The child gets a seekable descriptor, not a filename or URL. Disallow
// external resources (including file:), playlists and nested demuxers. Never
// forward parent credentials, FFREPORT, stderr or user-supplied filter strings.
func runDecoder(ctx context.Context, src *os.File, bin string, limit int, before, after []string) ([]byte, error) {
	path, err := exec.LookPath(bin)
	if err != nil || !filepath.IsAbs(path) {
		return nil, errors.New("local video reads require FFmpeg and ffprobe with fd: support")
	}
	if _, err := src.Seek(0, io.SeekStart); err != nil {
		return nil, errors.New("video snapshot unavailable")
	}
	args := []string{"-v", "error", "-max_alloc", "67108864", "-protocol_whitelist", "fd", "-format_whitelist", "mov,matroska,webm,avi", "-threads", "1", "-max_pixels", "16777216"}
	args = append(args, before...)
	args = append(args, "-i", "fd:")
	args = append(args, after...)
	cmd := subproc.CommandContext(ctx, path, args...)
	cmd.Env = []string{"LC_ALL=C"}
	cmd.Dir = os.TempDir()
	cmd.Stdin = src
	cmd.WaitDelay = time.Second
	pipe, err := cmd.StdoutPipe()
	if err != nil || cmd.Start() != nil {
		return nil, errors.New("cannot start local video decoder")
	}
	data, readErr := io.ReadAll(io.LimitReader(pipe, int64(limit)+1))
	if readErr != nil || len(data) > limit {
		_ = cmd.Process.Kill()
	}
	err = cmd.Wait()
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}
	if len(data) > limit {
		return nil, errors.New("video segment too large; request fewer frames or a smaller size")
	}
	if err != nil || readErr != nil || len(data) == 0 {
		return nil, errors.New("cannot decode video; use a trusted MP4, WebM or AVI and a recent FFmpeg with fd: support")
	}
	return data, nil
}

func probeLocalVideo(ctx context.Context, src *os.File) (videoMetadata, error) {
	var meta videoMetadata
	data, err := runDecoder(ctx, src, "ffprobe", 64<<10, []string{"-of", "json", "-show_entries", "stream=codec_type,width,height,avg_frame_rate,r_frame_rate,duration:stream_side_data=rotation:format=duration"}, nil)
	if err != nil {
		return meta, err
	}
	var info struct {
		Format  struct{ Duration string } `json:"format"`
		Streams []struct {
			Kind string `json:"codec_type"`
			videoSize
			Average  string                   `json:"avg_frame_rate"`
			Rate     string                   `json:"r_frame_rate"`
			Duration string                   `json:"duration"`
			Side     []struct{ Rotation int } `json:"side_data_list"`
		} `json:"streams"`
	}
	if json.Unmarshal(data, &info) != nil {
		return meta, errors.New("invalid video metadata")
	}
	meta.Duration, _ = strconv.ParseFloat(info.Format.Duration, 64)
	for _, stream := range info.Streams {
		if stream.Kind == "audio" {
			meta.Audio = true
		}
		if stream.Kind != "video" || meta.Width != 0 {
			continue
		}
		meta.Width, meta.Height = stream.Width, stream.Height
		for _, side := range stream.Side {
			if side.Rotation%180 != 0 {
				meta.Width, meta.Height = meta.Height, meta.Width
			}
		}
		if dur, err := strconv.ParseFloat(stream.Duration, 64); err == nil && dur > 0 {
			meta.Duration = dur
		}
		for _, rate := range []string{stream.Average, stream.Rate} {
			a, b, ok := strings.Cut(rate, "/")
			n, _ := strconv.ParseFloat(a, 64)
			d, _ := strconv.ParseFloat(b, 64)
			if ok && n > 0 && d > 0 {
				meta.FPS = n / d
				break
			}
		}
	}
	if !(meta.Duration > 0 && meta.Duration <= 86400 && meta.FPS > 0 && meta.FPS <= 1000) ||
		meta.Width <= 0 || meta.Height <= 0 || meta.Width > 8192 || meta.Height > 8192 || meta.Width*meta.Height > 16777216 {
		return meta, errors.New("missing or unsupported video duration, dimensions or source frame rate")
	}
	return meta, nil
}

func readLocalVideo(ctx context.Context, data string, item map[string]any) (json.RawMessage, string, error) {
	ctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	if ctx.Err() != nil {
		return nil, "", ctx.Err()
	}
	src, err := os.CreateTemp("", "hoxi-clip-*")
	if err != nil {
		return nil, "", errors.New("cannot prepare private video snapshot")
	}
	defer os.Remove(src.Name())
	defer src.Close()
	reader := base64.NewDecoder(base64.StdEncoding, strings.NewReader(data))
	n, err := io.Copy(src, io.LimitReader(reader, maxVideoSourceBytes+1))
	if err != nil || n <= 0 || n > maxVideoSourceBytes {
		return nil, "", errors.New("invalid video or attachment exceeds 20 MiB")
	}
	meta, err := probeLocalVideo(ctx, src)
	if err != nil {
		return nil, "", err
	}
	if item["type"] == "video_metadata_call" {
		raw, err := json.Marshal(meta)
		// Tool summaries also enter transcripts for other models. Keep all
		// source properties in the approved Responses payload only.
		return raw, "Video metadata read.", err
	}
	var opts videoReadOptions
	raw, err := json.Marshal(item)
	if err != nil || json.Unmarshal(raw, &opts) != nil {
		return nil, "", errors.New("invalid video read parameters")
	}
	end := meta.Duration
	if opts.End != nil {
		end = min(end, *opts.End)
	}
	span := end - opts.Start
	if opts.Start < 0 || span <= 0 || span > maxReadSeconds {
		return nil, "", errors.New("request an interval of up to 30 seconds within the clip")
	}
	var frames, audio bool
	for _, mod := range opts.Modalities {
		switch mod {
		case "frames":
			frames = true
		case "audio":
			audio = true
		default:
			return nil, "", errors.New("unknown video modality")
		}
	}
	if !frames && (!audio || !meta.Audio) {
		return nil, "", errors.New("no requested media available")
	}
	output := map[string]any{}
	if frames {
		images, err := readFrames(ctx, src, meta, opts, span)
		if err != nil {
			return nil, "", err
		}
		output["frames"] = images
	}
	if audio && meta.Audio {
		pcm, err := runDecoder(ctx, src, "ffmpeg", 1<<20, []string{"-nostdin", "-ss", decimal(opts.Start)}, []string{
			"-t", decimal(span), "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1",
		})
		if err != nil {
			return nil, "", err
		}
		if len(pcm) < 400 {
			return nil, "", errors.New("audio interval must include at least 12.5 ms")
		}
		output["audio"] = map[string]any{"start_seconds": opts.Start, "audio_url": "data:audio/wav;base64," + encodePCM(pcm)}
	}
	raw, err = json.Marshal(output)
	return raw, "Video segment read.", err
}

func decimal(n float64) string { return strconv.FormatFloat(n, 'f', 6, 64) }

func readFrames(ctx context.Context, src *os.File, meta videoMetadata, opts videoReadOptions, span float64) ([]map[string]any, error) {
	f := opts.Frames
	if f == nil || f.FPS < 0.001 || f.FPS > 60 || span*f.FPS > maxReadFrames {
		return nil, errors.New("request 1–32 frames with an explicit sampling rate up to 60 fps")
	}
	w, h := meta.Width, meta.Height
	filter := "trim=duration=" + decimal(span) + ",fps=fps=" + decimal(f.FPS) + ":start_time=0:round=up:eof_action=pass"
	if c := f.Crop; c != nil {
		if c.X < 0 || c.Y < 0 || c.Width <= 0 || c.Height <= 0 || c.X > w-c.Width || c.Y > h-c.Height {
			return nil, errors.New("invalid crop in source pixels")
		}
		w, h = c.Width, c.Height
		filter += fmt.Sprintf(",crop=%d:%d:%d:%d:exact=1", w, h, c.X, c.Y)
	}
	if f.Size != nil {
		w, h = f.Size.Width, f.Size.Height
	}
	if w < 1 || h < 1 || w > 4096 || h > 4096 || w*h > maxFramePixels {
		return nil, errors.New("request a smaller frame size, at most 1920x1080 pixels")
	}
	filter += fmt.Sprintf(",scale=%d:%d", w, h)
	count := int(math.Ceil(span*f.FPS - 1e-9))
	data, err := runDecoder(ctx, src, "ffmpeg", 10<<20, []string{"-nostdin", "-ss", decimal(opts.Start)}, []string{
		"-map", "0:v:0", "-vf", filter, "-frames:v", strconv.Itoa(count), "-threads", "1", "-q:v", "4", "-c:v", "mjpeg", "-f", "image2pipe", "pipe:1",
	})
	if err != nil {
		return nil, err
	}
	images := make([]map[string]any, 0, count)
	for i := 0; i < count; i++ {
		end := bytes.Index(data, []byte{0xff, 0xd9}) + 2
		if end < 2 {
			return nil, errors.New("not all frames available; try a shorter interval")
		}
		cfg, err := jpeg.DecodeConfig(bytes.NewReader(data[:end]))
		if err != nil || cfg.Width != w || cfg.Height != h {
			return nil, errors.New("invalid decoded video frame")
		}
		images = append(images, map[string]any{"timestamp_seconds": opts.Start + float64(i)/f.FPS, "image_url": "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(data[:end])})
		data = data[end:]
	}
	return images, nil
}

func encodePCM(pcm []byte) string {
	// FFmpeg's pipe WAV muxer cannot seek back to fill in the RIFF sizes.
	header := []byte("RIFF....WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\x3e\x00\x00\x00\x7d\x00\x00\x02\x00\x10\x00data....")
	binary.LittleEndian.PutUint32(header[4:], uint32(36+len(pcm)))
	binary.LittleEndian.PutUint32(header[40:], uint32(len(pcm)))
	return base64.StdEncoding.EncodeToString(append(header, pcm...))
}
