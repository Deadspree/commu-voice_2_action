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

}
