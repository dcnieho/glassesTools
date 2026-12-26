"""
Cast raw SMI ETG data into common format.

The output directory will contain:
    - frameTimestamps.tsv: frame number and corresponding timestamps for each frame in video
    - worldCamera.mp4: the video from the point-of-view scene camera on the glasses
    - gazeData.tsv: gaze data, where all 2D gaze coordinates are represented w/r/t the world camera,
                    and 3D coordinates in the coordinate frame of the glasses (may need rotation/translation
                    to represent in world camera's coordinate frame)
    - calibration.xml: info about the camera intrinsics and transform glasses coordinate system to
                       camera coordinate system
"""

import pathlib
import cv2
import pandas as pd
import numpy as np
import math
import configparser
import datetime
import warnings
import wave
from fractions import Fraction
from typing import Any
import av
import idf_exporter
from scipy.spatial.transform import Rotation

from ..recording import Recording
from ..eyetracker import EyeTracker
from .. import naming, process_pool, timestamps, video_utils


def preprocessData(output_dir: str|pathlib.Path, source_dir: str|pathlib.Path=None, rec_info: Recording=None, copy_scene_video = True, source_dir_as_relative_path = False) -> Recording:
    from . import check_folders, _store_data
    """
    Run all preprocessing steps on SMI data and store in output_dir
    """
    # NB: copy_scene_video input argument is ignored, the scene video as recorded by SMI cannot be used directly (see copySceneVideo())
    output_dir, source_dir, rec_info, _ = check_folders(output_dir, source_dir, rec_info, EyeTracker.SMI_ETG)
    print(f'processing: {source_dir.name} -> {output_dir}')


    ### check needed files are present
    print('  Check raw data...')
    if rec_info is not None:
        if not checkRecording(source_dir, rec_info):
            raise ValueError(f"A recording with the name \"{rec_info.name}\" was not found in the folder {source_dir}, or it is incomplete. The following files are needed: {', '.join(_getFileNames(rec_info))}.")
    else:
        recInfos = getRecordingInfo(source_dir)
        if recInfos is None:
            raise RuntimeError(f"The folder {source_dir} does not contain SMI ETG recordings.")
        rec_info = recInfos[0]  # take first, arbitrarily. If anything else wanted, user should call this function with a correct rec_info themselves

    # make output dirs
    if not output_dir.is_dir():
        output_dir.mkdir()


    #### prep the data
    print('  Getting camera calibration...')
    resolution = getCameraFromFile(source_dir, output_dir)
    checkSceneVideoResolution(source_dir, rec_info, resolution)
    print('  Prepping gaze data...')
    recording, sync = readGazeData(source_dir, rec_info)
    print('  Prepping scene video...')
    first_frame, frameTimestamps = copySceneVideo(source_dir, output_dir, rec_info, sync)
    gazeDf = formatGazeData(recording, sync, first_frame, len(frameTimestamps))

    _store_data(output_dir, gazeDf, frameTimestamps, rec_info, source_dir_as_relative_path=source_dir_as_relative_path)

    return rec_info


def _getFileNames(recInfo: Recording) -> list[str]:
    # gaze data, scene video, timestamps of the frames in the scene video, and camera calibration
    return [f'{recInfo.name}-recording{ext}' for ext in ('.idf', '.avi', '.avi.rmf')] + ['codec1.bin']


def getRecordingInfo(inputDir: str|pathlib.Path) -> list[Recording]:
    # returns None if directory does not any recordings
    inputDir = pathlib.Path(inputDir)

    # NB: can be multiple recordings in an SMI folder

    # but first see this is a recording folder at all
    if not (inputDir / 'codec1.bin').is_file():
        return None
    camInfo = readSMICamInfoFile(inputDir)
    serial = camInfo.get("MiiSimulation",'DeviceSerialNumber')

    # get recordings
    recInfos = []
    for r in sorted(inputDir.glob('*-recording.idf')):
        recInfo = Recording(source_directory=inputDir, eye_tracker=EyeTracker.SMI_ETG)
        recInfo.participant = inputDir.name
        recInfo.name = r.name[:-len('-recording.idf')]
        recInfo.glasses_serial = serial
        if not checkRecording(inputDir, recInfo):
            continue

        # get further info from the file with frame timestamps
        scene = idf_exporter.read_rmf(inputDir / f'{recInfo.name}-recording.avi.rmf')
        if len(scene['GrabTimestampNanosec'])<2:
            continue    # empty recording
        recInfo.duration = float(scene['GrabTimestampNanosec'][-1]-scene['GrabTimestampNanosec'][0])/1e6   # in ns, convert to ms
        if 'Recording Start Date' in scene['header']:
            recInfo.start_time = timestamps.Timestamp(int(datetime.datetime.strptime(scene['header']['Recording Start Date'], '%Y-%m-%d-%H-%M-%S').timestamp()))
        recInfos.append(recInfo)

    # should return None if no valid recordings found
    return recInfos if recInfos else None


def checkRecording(inputDir: str|pathlib.Path, recInfo: Recording) -> bool:
    """
    This checks that all files needed for the recording are there
    """
    return all((pathlib.Path(inputDir) / f).is_file() for f in _getFileNames(recInfo))


def readSMICamInfoFile(inputDir: str|pathlib.Path):
    with open(inputDir / 'codec1.bin', 'r') as file:
        camInfoStr = file.read().replace('## ', '')

    camInfo = configparser.ConfigParser(converters={'nparray': lambda x: np.fromstring(x,sep='\t')})
    camInfo.read_string(camInfoStr)
    return camInfo


def getCameraFromFile(inputDir: str|pathlib.Path, outputDir: str|pathlib.Path):
    """
    Read camera calibration from information file
    """
    camInfo = readSMICamInfoFile(inputDir)

    camera = {}
    camera['FOV'] = camInfo.getfloat("MiiSimulation",'SceneCamFOV')
    camera['resolution'] = np.array([camInfo.getint("MiiSimulation",'SceneCamWidth'), camInfo.getint("MiiSimulation",'SceneCamHeight')])
    camera['sensorOffsets'] = np.array([camInfo.getfloat("MiiSimulation",'SceneCamSensorOffsetX'), camInfo.getfloat("MiiSimulation",'SceneCamSensorOffsetY')])

    camera['radialDistortion'] = camInfo.getnparray("MiiSimulation",'SceneCamRadialDistortion')
    camera['tangentialDistortion'] = camInfo.getnparray("MiiSimulation",'SceneCamTangentialDistortion')

    camera['eulerAngles'] = np.array([camInfo.getfloat("MiiSimulation",'SceneCamOrX'), camInfo.getfloat("MiiSimulation",'SceneCamOrY'), camInfo.getfloat("MiiSimulation",'SceneCamOrZ')])

    # now turn these fields into focal length and principal point
    # 1. FOV is horizontal FOV of camera, given resolution we can compute
    # focal length. We assume vertical focal length is the same, best we can do
    fl = camera['resolution'][0]/(2*math.tan(camera['FOV']/2/180*math.pi))
    camera['focalLength'] = np.array([fl, fl])
    # 2. sensor offsets seem to be relative to center of sensor
    camera['principalPoint'] = camera['resolution']/2.+camera['sensorOffsets']
    # 3. turn euler angles into rotation matrix (180-Rz because for SMI's glasses coordinate system positive X is leftward
    # and positive Y upward (as seen by the wearer), whereas for the camera they are rightward and downward)
    camera['rotation'] = Rotation.from_euler('XYZ', [camera['eulerAngles'][0], camera['eulerAngles'][1], 180-camera['eulerAngles'][2]], degrees=True).as_matrix()
    # 4. SMI provides the position of the camera in the glasses coordinate system. We need the translation that, together
    # with the above rotation, transforms glasses coordinates to camera coordinates: x_cam = rotation @ x_glasses + position
    camera['position'] = -camera['rotation'] @ camInfo.getnparray("MiiSimulation",'SceneCamPos')
    # NB: projecting the gaze vectors to the scene video with the above yields SMI's binocular gaze point to within about a
    # pixel. For that, distortion has to be ignored as SMI's software doesn't take it into account. The camera does have it

    # turn into camera matrix and distortion coefficients as used by OpenCV
    camera['cameraMatrix'] = np.identity(3)
    camera['cameraMatrix'][0,0] = camera['focalLength'][0]
    camera['cameraMatrix'][1,1] = camera['focalLength'][1]
    camera['cameraMatrix'][0,2] = camera['principalPoint'][0]
    camera['cameraMatrix'][1,2] = camera['principalPoint'][1]

    camera['distCoeff'] = np.zeros(5)
    camera['distCoeff'][:2]  = camera['radialDistortion'][:2]
    camera['distCoeff'][2:4] = camera['tangentialDistortion']
    camera['distCoeff'][4]   = camera['radialDistortion'][2]


    # store to file
    fs = cv2.FileStorage(outputDir / naming.scene_camera_calibration_fname, cv2.FILE_STORAGE_WRITE)
    for key,value in camera.items():
        fs.write(name=key,val=value)
    fs.release()

    return camera['resolution']


def checkSceneVideoResolution(inputDir: pathlib.Path, recInfo: Recording, resolution: np.ndarray):
    """
    Check that the camera calibration is for the resolution at which the scene video was recorded
    """
    with av.open(inputDir / f'{recInfo.name}-recording.avi', 'r') as inp:
        stream           = inp.streams.video[0]
        video_resolution = (stream.width, stream.height)
    if video_resolution!=tuple(resolution):
        raise RuntimeError(f'The scene video of recording {recInfo.name} has a resolution of {video_resolution[0]}x{video_resolution[1]}, but the camera calibration is for {resolution[0]}x{resolution[1]}. This is not supported, contact developer')


def readGazeData(inputDir: pathlib.Path, recInfo: Recording) -> tuple[dict[str,Any], dict[str,Any]]:
    """
    Read gaze data, and determine where in the scene video each gaze sample is
    """
    idf_file, rmf_file = [inputDir / f'{recInfo.name}-recording{ext}' for ext in ('.idf', '.avi.rmf')]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        recording = idf_exporter.read_idf(idf_file)
        sync      = idf_exporter.sync_to_video(recording, idf_exporter.read_rmf(rmf_file))
    # issue again as warnings that are shown to the user
    for w in caught:
        warnings.warn(f'Recording {recInfo.name}: {w.message}', process_pool.ProcessingWarning)
    if 'B' not in recording['samples']:
        raise RuntimeError(f'The gaze data file {idf_file} does not contain the gaze point on the scene video (B POR), cannot be used')
    return recording, sync


def copySceneVideo(inputDir: pathlib.Path, outputDir: pathlib.Path, recInfo: Recording, sync: dict[str,Any]) -> tuple[int, pd.DataFrame]:
    """
    Copy scene video to an mp4 file, and add the sound (which SMI stores in a separate file).

    Most SMI scene videos do not start with a key frame. OpenCV (and other software using ffmpeg) silently skips the
    first frames of such videos, so that all frame numbers are wrong and seeking ends up at the wrong frame. So leave
    out the frames before the first key frame, which cannot be decoded anyway. The rest of the video is copied as is,
    without transcoding, so quality and timestamps of the frames are unchanged. NB: the first frame of the output video
    thus usually does not have timestamp 0.

    Returns:
        - number of the output video's first frame in the recorded video
        - dataframe with frame timestamps
    """
    inFile  = inputDir / f'{recInfo.name}-recording.avi'
    outFile = outputDir / f'{naming.scene_camera_video_fname_stem}.mp4'

    audio = getAudio(inputDir, recInfo, sync)
    pts   = []  # in ms
    with av.open(inFile, 'r') as inp, av.open(outFile, 'w', format='mp4') as out:
        in_stream  = inp.streams.video[0]
        out_stream = out.add_stream_from_template(in_stream)
        if audio is not None:
            sound, sample_rate = audio
            audio_stream = out.add_stream('aac', rate=sample_rate, layout='mono')
            audio_pos    = 0

        for packet in inp.demux(in_stream):
            if packet.pts is None or (not pts and not packet.is_keyframe):
                continue
            pts.append(float(packet.pts*packet.time_base*1000))
            packet.stream = out_stream
            out.mux(packet)

            # add the sound up to this frame
            if audio is not None:
                audio_end = min(int(pts[-1]/1000*sample_rate), len(sound))
                if audio_end-audio_pos>=sample_rate:
                    _addAudio(out, audio_stream, sound, sample_rate, audio_pos, audio_end)
                    audio_pos = audio_end

        if not pts:
            raise RuntimeError(f'The scene video {inFile} contains no key frames, cannot be used')
        if audio is not None:
            _addAudio(out, audio_stream, sound, sample_rate, audio_pos, len(sound))
            out.mux(audio_stream.encode(None))
    recInfo.scene_video_file = outFile.name

    # check timestamps are unchanged
    frameTimestamps = video_utils.get_frame_timestamps_from_video(outFile)
    if len(frameTimestamps)!=len(pts) or not np.allclose(frameTimestamps['timestamp'], pts, rtol=0, atol=.01):
        raise RuntimeError(f'Timestamps of the frames in the scene video changed when copying {inFile} to {outFile}, contact developer')

    # check that frames in the video are those for which we have timestamps
    first_frame = round(pts[0]/1000*sync['frameRate'])
    n_frame     = first_frame+len(pts)
    if n_frame!=len(sync['frameClock']):
        warnings.warn(f"Recording {recInfo.name}: the scene video has {n_frame} frames, but there are timestamps for {len(sync['frameClock'])} frames. Synchronization between gaze and scene video may be incorrect.", process_pool.ProcessingWarning)
    return first_frame, frameTimestamps


def _addAudio(container: av.container.OutputContainer, stream: av.AudioStream, sound: np.ndarray, sample_rate: int, start: int, end: int):
    if end<=start:
        return
    frame = av.AudioFrame.from_ndarray(sound[None,start:end], format='s16', layout='mono')
    frame.sample_rate = sample_rate
    frame.time_base   = Fraction(1, sample_rate)
    frame.pts         = start
    container.mux(stream.encode(frame))


def getAudio(inputDir: pathlib.Path, recInfo: Recording, sync: dict[str,Any]) -> tuple[np.ndarray, int]|None:
    """
    Get sound that goes with the scene video, such that the first sample is at time 0 of the video

    Returns None if there is no sound, else the sound and its sample rate
    """
    wavFile = inputDir / f'{recInfo.name}-recording.wav'
    rmfFile = inputDir / f'{recInfo.name}-recording.wav.rmf'
    if not wavFile.is_file() or not rmfFile.is_file():
        return None
    with wave.open(str(wavFile), 'rb') as f:
        sample_rate = f.getframerate()
        n_channel   = f.getnchannels()
        if f.getsampwidth()!=2 or f.getnframes()==0:
            return None
        sound = np.frombuffer(f.readframes(f.getnframes()), '<i2').reshape(-1,n_channel).mean(axis=1)
    chunks = idf_exporter.read_rmf(rmfFile)
    if len(chunks['GrabTimestampNanosec'])==0:
        return None

    # chunks of sound are timestamped when they arrived, so at their end. This is on the same clock as the gaze samples
    chunk_end = np.cumsum(chunks['WaveChunkByteSize'])/(2*n_channel)/sample_rate*1000
    start     = np.median(chunks['GrabTimestampNanosec']/1e6 - chunk_end)
    # get which part of the sound goes with each moment in the video. NB: not simply an offset, as SMI's scene video
    # plays slightly too fast
    n_frame   = len(sync['frameClock'])
    t         = np.arange(int(n_frame/sync['frameRate']*sample_rate))/sample_rate
    t         = np.interp(t*sync['frameRate'], np.arange(n_frame), sync['frameClock']) - sync['latency']
    sound     = np.interp((t-start)/1000*sample_rate, np.arange(len(sound)), sound, left=0, right=0)
    return np.round(sound).astype(np.int16), sample_rate


def formatGazeData(recording: dict[str,Any], sync: dict[str,Any], first_frame: int, n_frame: int) -> pd.DataFrame:
    """
    format gaze data to get the gaze coordinates w.r.t. world camera

    first_frame: number of the scene video's first frame in the video as recorded by SMI
    n_frame:     number of frames in the scene video

    Returns:
        - formatted dataframe with cols for timestamp, frame_idx, and gaze data
    """
    samples = recording['samples']

    # NB: SMI's software links gaze samples to scene video frames based on when frames arrived at the computer, which is
    # irregular. This is why there are sometimes one, and sometimes five samples for a frame in exports from BeGaze.
    # idf_exporter's sync_to_video() has removed this jitter. The timestamps used here are such that samples have the
    # frame with the nearest timestamp as their frame. What remains is a possible constant offset due to SMI's assumption
    # about the delay of the scene camera. If that matters, use gazeMapper's VOR sync.
    frame_idx = np.where(sync['frame']>=0, sync['frame']-first_frame, -1)
    frame_idx[(frame_idx<0) | (frame_idx>=n_frame)] = -1    # not in the video
    df = pd.DataFrame({'timestamp': sync['framePos']/sync['frameRate']*1000,   # s -> ms
                       'frame_idx': frame_idx})

    for eye in ('L','R'):
        if eye not in samples:
            continue
        e = eye.lower()
        for field,name in (('eyePos',f'gaze_ori_{e}'), ('pupRadius',f'pup_diam_{e}'), ('gazeVec',f'gaze_dir_{e}')):
            if field not in samples[eye]:
                continue
            if field=='pupRadius':
                df[name] = 2*samples[eye][field]
            else:
                df[[f'{name}_{ax}' for ax in 'xyz']] = samples[eye][field]
    df[['gaze_pos_vid_x','gaze_pos_vid_y']] = samples['B']['gaze']
    for eye in ('L','R'):
        if eye not in samples:
            continue
        e = eye.lower()
        if 'pupDiam' in samples[eye]:
            df[[f'pup_diam_{e}_px_x',f'pup_diam_{e}_px_y']] = samples[eye]['pupDiam']
    # NB: the file also contains a gaze point on the scene video per eye (L POR and R POR). These are not used as they appear
    # to be uncalibrated: they are often more than 100 pixels from the binocular gaze point and from the per-eye gaze vectors

    return df.set_index('timestamp')
