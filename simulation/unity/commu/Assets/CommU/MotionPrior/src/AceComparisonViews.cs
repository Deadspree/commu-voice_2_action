using System.Collections.Generic;
using UnityEngine;

// Six cameras observe the same three animated subjects; playback is evaluated once.
[DefaultExecutionOrder(600)]
public class AceComparisonViews : MonoBehaviour
{
    public AceHumanComparison comparison;
    public int headerPixels=294;
    public float orthographicSize=9.5f;
    public Camera[] Cameras {get;private set;}
    readonly Dictionary<GameObject,int> layers=new Dictionary<GameObject,int>();
    bool originalCameraEnabled;
    void Start(){Configure();}
    void Layer(Renderer[] renderers,int layer)
    {
        foreach(var r in renderers){var go=r.gameObject;if(!layers.ContainsKey(go))layers[go]=go.layer;go.layer=layer;}
    }
    public void Configure()
    {
        if(!comparison)comparison=GetComponent<AceHumanComparison>();
        if(!comparison||!comparison.bestRig||!comparison.lastRig)return;
        if(Cameras==null)
        {
            originalCameraEnabled=comparison.view&&comparison.view.enabled;if(comparison.view)comparison.view.enabled=false;
            Cameras=new Camera[6];
            for(int i=0;i<6;i++)
            {
                var go=new GameObject((i<3?"Front ":"Side ")+(i%3==0?"Human":i%3==1?"GAN 20-20-140":"GAN 30-20-140"));go.transform.SetParent(transform,false);
                var c=go.AddComponent<Camera>();c.orthographic=true;c.clearFlags=CameraClearFlags.SolidColor;c.backgroundColor=new Color(.85f,.88f,.91f);c.cullingMask=1<<(29+i%3);c.depth=i+1;Cameras[i]=c;
            }
        }
        Layer(comparison.GetComponentsInChildren<Renderer>(true),29);
        Layer(comparison.bestRig.GetComponentsInChildren<Renderer>(true),30);
        Layer(comparison.lastRig.GetComponentsInChildren<Renderer>(true),31);
        UpdateLayout(Screen.width,Screen.height);
    }
    public void UpdateLayout(int width,int height)
    {
        if(Cameras==null)return;
        float available=Mathf.Clamp01((height-headerPixels)/(float)Mathf.Max(height,1));float row=available*.5f;
        for(int i=0;i<6;i++)
        {
            int col=i%3;var center=col==0?comparison.humanAnchor+Vector3.down*2:col==1?comparison.bestRig.basePoint.position+Vector3.up*6:comparison.lastRig.basePoint.position+Vector3.up*6;
            var c=Cameras[i];c.rect=new Rect(col/3f,i<3?row:0,1f/3f,row);c.orthographicSize=orthographicSize;
            c.transform.position=center+(i<3?new Vector3(0,0,-40):new Vector3(40,0,0));c.transform.LookAt(center);
        }
    }
    void LateUpdate(){Configure();}
    void OnGUI()
    {
        if(Cameras==null)return;
        float row=(Screen.height-headerPixels)*.5f;
        var style=new GUIStyle(GUI.skin.box){alignment=TextAnchor.MiddleCenter,fontSize=13};style.normal.textColor=Color.white;
        for(int i=0;i<6;i++)
        {
            string subject=i%3==0?"BEAT2 HUMAN":i%3==1?"GAN last.pt | prior 20/20/140":"GAN last.pt | prior 30/20/140";
            GUI.Box(new Rect(i%3*Screen.width/3f+4,headerPixels+(i<3?0:row)+3,Screen.width/3f-8,23),(i<3?"FRONT — ":"SIDE — ")+subject,style);
        }
    }
    void OnDisable()
    {
        bool hadCameras=Cameras!=null;
        foreach(var item in layers)if(item.Key)item.Key.layer=item.Value;layers.Clear();
        if(Cameras!=null)foreach(var c in Cameras)if(c)DestroyImmediate(c.gameObject);Cameras=null;
        if(hadCameras&&comparison&&comparison.view)comparison.view.enabled=originalCameraEnabled;
    }
}
