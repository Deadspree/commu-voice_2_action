using System;
using System.Collections;
using System.Text;
using UnityEngine;
using UnityEngine.Networking;

namespace CommU.JointCheck
{
public interface ICommUJointTransport
{
    IEnumerator Send(string endpoint, string json, Action<bool, string> completed);
}

public sealed class CommUJointTransport : ICommUJointTransport, IDisposable
{
    private UnityWebRequest active;

    public static string Endpoint(string address)
    {
        if (!Uri.TryCreate(address, UriKind.Absolute, out var uri) ||
            (uri.Scheme != "http" && uri.Scheme != "https") ||
            !string.IsNullOrEmpty(uri.UserInfo) || !string.IsNullOrEmpty(uri.Query) ||
            !string.IsNullOrEmpty(uri.Fragment))
            throw new ArgumentException(
                "Enter an HTTP(S) robot URL without credentials or a query.");
        string path = uri.GetLeftPart(UriPartial.Path).TrimEnd('/');
        return path.EndsWith("/post", StringComparison.Ordinal) ? path : path + "/post";
    }

    public IEnumerator Send(string endpoint, string json, Action<bool, string> completed)
    {
        using (var request = new UnityWebRequest(endpoint, "POST"))
        {
            active = request;
            request.uploadHandler = new UploadHandlerRaw(Encoding.UTF8.GetBytes(json));
            request.downloadHandler = new DownloadHandlerBuffer();
            request.SetRequestHeader("Content-Type", "application/json");
            request.timeout = 5;
            try
            {
                UnityWebRequestAsyncOperation operation = null;
                string startError = null;
                try
                {
                    operation = request.SendWebRequest();
                }
                catch (Exception error)
                {
                    startError = error.Message;
                }
                if (startError != null)
                {
                    completed(
                        false,
                        "Request could not start: " + startError +
                            ". If HTTP is blocked, stop Play and reopen CommU > Hardware > Open Joint Check. No retry was sent.");
                    yield break;
                }
                yield return operation;
                bool ok = request.result == UnityWebRequest.Result.Success;
                string body = request.downloadHandler.text;
                completed(ok,
                          ok ? $"HTTP {request.responseCode}: {body}"
                             : $"{request.error}. Delivery may be uncertain; no retry was sent.");
            }
            finally
            {
                active = null;
            }
        }
    }

    public void Dispose() => active?.Abort();
}

public static class CommUJointCommands
{
    [Serializable]
    private class Envelope
    {
        public string id = Guid.NewGuid().ToString();
        public string topic = "command";
        public int client = 0;
        public string room = "unity_joint_check";
        public int commu = 0;
        public string messageClass;
        public string label;
    }

    [Serializable]
    private sealed class Move : Envelope
    {
        public int joint;
        public float angle;
        public float speed;
    }

    [Serializable]
    private sealed class Pose : Envelope
    {
        public int[] joints;
        public float[] angles;
        public float[] speeds;
    }

    private static string Json(object value) =>
        JsonUtility.ToJson(value).Replace("\"messageClass\":", "\"@class\":");

    public static string Single(int joint, float angle, float speed) =>
        Json(new Move { messageClass = "commu.message.MoveInfo", label = "move", joint = joint,
                        angle = angle, speed = speed });

    public static string All(float[] angles, float[] speeds)
    {
        if (angles == null || speeds == null || angles.Length != 14 || speeds.Length != 14)
            throw new ArgumentException("Pose commands require 14 angles and 14 speeds.");
        var ids = new int[angles.Length];
        for (int i = 0; i < ids.Length; i++)
        {
            ids[i] = i;
        }
        return Json(new Pose { messageClass = "commu.message.MoveMultiInfo", label = "move_multi",
                               joints = ids, angles = angles, speeds = speeds });
    }

    public static string IdleOff() =>
        Json(new Envelope { messageClass = "commu.message.CommandInfo", label = "idle_off" });
}
}
