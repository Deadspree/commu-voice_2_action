Shader "CommU/Direct IK Point"
{
 Properties { _Color ("Color", Color) = (1,1,1,1) }
 SubShader { Tags { "Queue"="Overlay" "RenderType"="Transparent" }
  Pass { ZTest Always ZWrite Off Cull Back
   CGPROGRAM
   #pragma vertex vert
   #pragma fragment frag
   #include "UnityCG.cginc"
   fixed4 _Color;
   float4 vert(float4 p:POSITION):SV_POSITION { return UnityObjectToClipPos(p); }
   fixed4 frag():SV_Target { return _Color; }
   ENDCG
  }
 }
}
